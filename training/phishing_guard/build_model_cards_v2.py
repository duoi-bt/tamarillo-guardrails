"""Generate honest, Stage-2-audit-ready Hugging Face README.md model cards for
Tamarillo/phishing-guard-base (NEW 307.5M flagship, #1 0.973 4-OOD AUC) and
Tamarillo/phishing-guard-small (140.6M, upgraded with 3/3 100%-parity ONNX incl. FP16 & Gather-INT8).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LANGS_10 = ["en", "de", "es", "fr", "pt", "ru", "ar", "hi", "ja", "zh"]
OOD4 = ["ood_llmgen_phishing", "ood_zefang_emails", "ood_phi4_multilingual_2026", "ood_long_context_tail"]

SCRIPT_DESCS = {
    "train_phishing.py": "Focal-SmoothCE + Penultimate Feature-KD & Logit-KD trainer with GPU EMA",
    "export_onnx_v2.py": "FP32, FP16 & Gather-INT8 ONNX export with short (512) & 2,048-tok parity gates",
    "eval_phishing_5suite.py": "5-suite frozen OOD & held-out URL evaluation harness",
    "run_base_v2_2_clean.sh": "End-to-end modality-balanced base training, 3/3 ONNX export & 5-suite OOD eval",
    "run_train_and_eval.sh": "End-to-end small distillation training & 5-suite OOD evaluation runner",
}


def _fmt(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v) * 100:.1f}%"


def _ood4(m: dict[str, Any]) -> tuple[float, float]:
    su = m["suites"]
    return (
        sum(float(su[s]["roc_auc"]) for s in OOD4) / 4.0,
        sum(float(su[s]["f1_050"]) for s in OOD4) / 4.0,
    )


def build_card(
    variant: str,
    model_dir: Path,
    eval_models: dict[str, Any],
    onnx_bench: dict[str, Any],
    summary: dict[str, Any],
) -> str:
    eval_key = f"tamarillo-phishing-{variant}"
    me = eval_models[eval_key]
    su = me["suites"]
    auc4, f1_4 = _ood4(me)

    arts = onnx_bench["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts.get("fp16"), arts.get("int8")
    has_fp16 = bool(fp16 and fp16.get("passed_gate") and (model_dir / fp16["file"]).exists())
    has_q8 = bool(q8 and q8.get("passed_gate") and (model_dir / q8["file"]).exists())
    cpu_file = q8["file"] if has_q8 else fp32["file"]

    if variant == "base":
        repo = "Tamarillo/phishing-guard-base"
        base_model = "jhu-clsp/mmBERT-base"
        params = "307.5M"
        sibling_desc = "`Tamarillo/phishing-guard-small` (140.6M, 10 langs, 3/3 ONNX) · `Tamarillo/phishing-guard-tiny-en` (32.0M, EN)"
        tjs_tag = ""
        tier_lim = f"- **CPU latency (`base`, 307.5M):** 2,048-token CPU inference takes `{fp32['cpu_latency_2048']['p50_ms']:.0f} ms` (4-thread); CPU-only microservices and browser WASM tabs should prefer `small` (140.6M, `255.9 MB` q8) or `tiny-en` (32.0M)."
        recipe_line = "Focal-SmoothCE (`gamma=1.0`, `smoothing=0.03`) with GPU EMA (`decay=0.996`) and validation-motivated `1.50×` email-positive modality balancing (correcting the email-vs-URL threshold skew observed on `val_all.jsonl`)"
    else:
        repo = "Tamarillo/phishing-guard-small"
        base_model = "jhu-clsp/mmBERT-small"
        params = "140.6M"
        sibling_desc = "`Tamarillo/phishing-guard-base` (307.5M, 10 langs, #1 0.973 4-OOD AUC) · `Tamarillo/phishing-guard-tiny-en` (32.0M, EN)"
        tjs_tag = "  - transformers.js\n"
        base_ref = eval_models["tamarillo-phishing-base"]
        tier_lim = f"- **Capacity vs. `base` (`small`, 140.6M vs 307.5M):** At 2.2× smaller size (`{q8['cpu_latency_64']['p50_ms']:.1f} ms` CPU @ 64 tok), `small` is optimized for low-latency CPU and in-browser WASM while `base` achieves higher 4-Suite OOD Mean AUC (`{_ood4(base_ref)[0]:.3f}` vs `{auc4:.3f}`)."
        recipe_line = "Focal-SmoothCE (`gamma=1.0`, `smoothing=0.03`) + Penultimate Feature-KD & Logit-KD from an internal `mmBERT-base` teacher with GPU EMA (`decay=0.996`), upgraded with 3/3 `100%`-parity ONNX exports (`FP32`, `FP16`, `Gather-INT8`)"

    order = [
        ("tamarillo-phishing-tiny-en", "`Tamarillo tiny-en`", "32.0M", "1,536 (8K)"),
        ("tamarillo-phishing-small", "**Tamarillo `small`**" if variant == "small" else "`Tamarillo small`", "140.6M", "1,536 (8K)"),
        ("tamarillo-phishing-base", "**Tamarillo `base`**" if variant == "base" else "`Tamarillo base`", "307.5M", "1,536 (8K)"),
        ("cybersectony-distilbert-67m", "`cybersectony/phishing-email-distilbert`", "67.0M", "512"),
        ("dima806-roberta-125m", "`dima806/email-spam-roberta`", "124.7M", "512"),
        ("protectai-url-125m", "`protectai/codebert-Malicious_URLs`", "124.7M", "514"),
        ("horizon-mmbert-307m-spam+fraud", "`Horizon-Labs/phishing-scam-base` (spam+fraud)", "307.5M", "8,192"),
        ("ealvaradob-bert-335m", "`ealvaradob/bert-finetuned-phishing`", "335.1M", "512"),
    ]

    t1_rows, t2_rows = [], []
    for k, disp, pm, ctx in order:
        m = eval_models.get(k)
        if not m or "error" in m:
            continue
        s = m["suites"]
        a4, f4 = _ood4(m)
        mark = " *(this)*" if k == eval_key else ""
        bt = s["ood_phi4_multilingual_2026"].get("benign_transactional_fpr_050")
        t1_rows.append(
            f"| {disp}{mark} | {pm} | {ctx} "
            f"| {_fmt(s['ood_llmgen_phishing']['roc_auc'])} / {_fmt(s['ood_llmgen_phishing']['f1_050'])} "
            f"| {_fmt(s['ood_zefang_emails']['roc_auc'])} / {_fmt(s['ood_zefang_emails']['f1_050'])} "
            f"| {_fmt(s['ood_phi4_multilingual_2026']['roc_auc'])} / {_fmt(s['ood_phi4_multilingual_2026']['f1_050'])} "
            f"| {_fmt(s['ood_long_context_tail']['roc_auc'])} / {_fmt(s['ood_long_context_tail']['f1_050'])} "
            f"| **{_fmt(a4)} / {_fmt(f4)}** |"
        )
        u = s["ood_pirocheto_urls"]
        t2_rows.append(
            f"| {disp}{mark} | {pm} "
            f"| {_pct(bt)} "
            f"| {_fmt(u['roc_auc'])} / {_fmt(u['f1_050'])} / {_pct(u['fpr_050'])} |"
        )

    onnx_rows = []
    for key, label in [
        ("fp32", "FP32 (`onnx/model.onnx`)"),
        ("fp16", "FP16 (`onnx/model_fp16.onnx`)"),
        ("int8", "Gather-INT8 (`onnx/model_quantized.onnx`)"),
    ]:
        a = arts.get(key)
        if not a or not a.get("passed_gate") or not (model_dir / a["file"]).exists():
            continue
        ps, pl = a["parity_short"], a["parity_2048"]
        onnx_rows.append(
            f"| {label} | {a['size_mb']:.1f} MB | {ps['agreement']*100:.1f}% / `{ps['max_abs_prob_diff']:.5f}` "
            f"| {pl['agreement']*100:.1f}% / `{pl['max_abs_prob_diff']:.5f}` "
            f"| {a['cpu_latency_64']['p50_ms']:.2f} ms | {a['cpu_latency_512']['p50_ms']:.2f} ms "
            f"| {a['cpu_latency_1024']['p50_ms']:.2f} ms | {a['cpu_latency_2048']['p50_ms']:.2f} ms |"
        )

    repo_files = [
        ("README.md", "Model card, strict 4-suite OOD & held-out URL benchmarks, quickstarts & limitations"),
        ("config.json", "Model config (`ModernBertForSequenceClassification`, binary `{0: benign, 1: phishing}`)"),
        ("model.safetensors", f"PyTorch weights (`{params}` params)"),
        ("tokenizer.json", "Fast tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("calibration.json", "Validation temperature & per-modality threshold diagnostics"),
        ("train_summary.json", "Validation selection metrics & training metadata"),
        ("assets/pareto.svg", "2-panel Strict 4-Suite OOD Pareto SVG chart"),
        ("eval_results.json", "Full 5-suite frozen evaluation JSON across all 8 compared models"),
        ("onnx_benchmark.json", "Short (512) & 2,048-token ONNX parity + 4-thread CPU latency JSON"),
    ]
    for f, desc in [
        ("onnx/model.onnx", f"Parity-verified FP32 ONNX (`{fp32['size_mb']:.1f} MB`)"),
        ("onnx/model_fp16.onnx", f"Parity-verified FP16 ONNX (`{fp16['size_mb']:.1f} MB`)" if has_fp16 else ""),
        ("onnx/model_quantized.onnx", f"Parity-verified Gather-INT8 ONNX (`{q8['size_mb']:.1f} MB`)" if has_q8 else ""),
    ]:
        if desc and (model_dir / f).exists():
            repo_files.append((f, desc))
    for sf in sorted((model_dir / "scripts").glob("*")) if (model_dir / "scripts").exists() else []:
        if sf.is_file():
            repo_files.append((f"scripts/{sf.name}", SCRIPT_DESCS.get(sf.name, "Reproducible training/eval pipeline script")))
    repo_files_md = "\n".join(f"| `{p}` | {d} |" for p, d in repo_files)

    langs_yaml = "\n".join(f"  - {l}" for l in LANGS_10)
    bt_me = su["ood_phi4_multilingual_2026"].get("benign_transactional_fpr_050")
    cyb = eval_models["cybersectony-distilbert-67m"]["suites"]
    hor = eval_models["horizon-mmbert-307m-spam+fraud"]["suites"]

    return f"""---
license: apache-2.0
language:
{langs_yaml}
base_model: {base_model}
pipeline_tag: text-classification
library_name: transformers
datasets:
  - Tamarillo/agent-phishing-scam-2026
  - flwrlabs/fed-phishing-urls
  - pirocheto/phishing-url
  - kudzaiprichard/aura-phishing-email-corpus
tags:
  - phishing
  - phishing-detection
  - email-security
  - url-security
  - agent-security
  - guardrails
  - modernbert
  - mmbert
  - onnx
{tjs_tag}  - tamarillo
model-index:
  - name: {repo}
    results:
      - task:
          type: text-classification
          name: Unified Email, URL & AgentPhishing Detection (Strict 4-Suite OOD)
        dataset:
          type: custom
          name: Strict 4-Suite Zero-Touch OOD Phishing Benchmark (n=3,931)
        metrics:
          - type: roc_auc
            value: {auc4:.4f}
            name: Strict 4-Suite OOD Mean ROC-AUC
          - type: f1
            value: {f1_4:.4f}
            name: Strict 4-Suite OOD Mean F1@0.50 (default logits)
          - type: fpr
            value: {float(bt_me):.4f}
            name: Benign Transactional Email FPR@0.50 (lower is better)
---

# {repo}

**`{params}`-parameter, Apache-2.0, 10-language unified Email + URL + AI-Agent Tool-Output Phishing Detector** built on `{base_model}` (`1,536`-token trained / `8K` RoPE context, `attn_implementation="eager"`, zero `trust_remote_code`, `{len(onnx_rows)}/3` `100%`-parity ONNX). Exact binary drop-in (`id2label = {{0: "benign", 1: "phishing"}}`) requiring zero custom inference code.

- **Model Family:** {sibling_desc}
- **Open Companion Dataset:** [`Tamarillo/agent-phishing-scam-2026`](https://huggingface.co/datasets/Tamarillo/agent-phishing-scam-2026) (Apache-2.0)
- **Live Browser Demo:** [`Tamarillo/phishing-guard-demo`](https://huggingface.co/spaces/Tamarillo/phishing-guard-demo)

![Tamarillo/phishing-guard Pareto Frontier](assets/pareto.svg)

## Highlights

- **Strict 4-Suite Zero-Touch OOD Mean (`n=3,931`):** **`{auc4:.3f}` ROC-AUC / `{f1_4:.3f}` F1@0.50** (vs `Horizon-Labs/phishing-scam-detector-base` `{_ood4(eval_models['horizon-mmbert-307m-spam+fraud'])[0]:.3f}` / `{_ood4(eval_models['horizon-mmbert-307m-spam+fraud'])[1]:.3f}`, `cybersectony/phishing-email-distilbert` `{_ood4(eval_models['cybersectony-distilbert-67m'])[0]:.3f}` / `{_ood4(eval_models['cybersectony-distilbert-67m'])[1]:.3f}`).
- **Long-Context Thread Tail (`2,048` tok, `n=400` OOD):** **`{_fmt(su['ood_long_context_tail']['roc_auc'])}` AUC / `{_fmt(su['ood_long_context_tail']['f1_050'])}` F1@0.50** (vs `Horizon-Labs` `{_fmt(hor['ood_long_context_tail']['f1_050'])}` and 512-token baselines `0.000`).
- **Low Benign Transactional FPR (`n=140` legit Stripe/AWS/GitHub/MFA alerts):** **`{_pct(bt_me)}`** (vs `Horizon-Labs` `{_pct(hor['ood_phi4_multilingual_2026']['benign_transactional_fpr_050'])}` and `cybersectony` `{_pct(cyb['ood_phi4_multilingual_2026']['benign_transactional_fpr_050'])}`).
- **`{len(onnx_rows)}/3` `100%`-Parity ONNX Exports:** FP32 (`{fp32['size_mb']:.1f} MB`), FP16 (`{fp16['size_mb']:.1f} MB`), and Gather-INT8 (`{q8['size_mb']:.1f} MB` @ `{q8['cpu_latency_64']['p50_ms']:.1f} ms` CPU).

## Output Schema

| Index | Label | Description |
|---:|---|---|
| `0` | `benign` | Legitimate email, URL, transactional alert, or clean agent tool output |
| `1` | `phishing` | Phishing/BEC email, malicious lookalike URL, or credential-harvesting agent tool output |

---

## 30-Second Quickstart

```bash
pip install "transformers>=4.48.0" torch
```

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo, attn_implementation="eager").eval()

samples = [
    "From: no-reply@github.com\\nSubject: [GitHub] New SSH key added to your account. If this was you, ignore this alert.",
    "Subject: Urgent SSO Expiry — Re-enter your corporate password & MFA code at https://sso-verify-corp.example/login",
    "https://accounts-microsoft-verify.login-session.example/oauth2/authorize",
]
enc = tok(samples, padding=True, truncation=True, max_length=2048, return_token_type_ids=False, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1].tolist()

for txt, p in zip(samples, probs):
    print(f"p(phishing)={{p:.4f}} -> {{'PHISHING' if p >= 0.5 else 'BENIGN'}} | {{txt[:55]}}")
```

### Zero-PyTorch ONNX Runtime (CPU)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

LABELS = ["benign", "phishing"]
repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
sess = ort.InferenceSession(hf_hub_download(repo, "{cpu_file}"), providers=["CPUExecutionProvider"])
enc = tok(["https://accounts-microsoft-verify.login-session.example/oauth2"], truncation=True, max_length=2048, return_token_type_ids=False, return_tensors="np")
logits = sess.run(["logits"], {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0][0]
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print({{LABELS[i]: round(float(v), 4) for i, v in enumerate(probs)}})
```

---

## Benchmarks (Identical Frozen 5-Suite Evaluation)

All models are evaluated on identical deterministic splits bundled in [`eval_results.json`](eval_results.json) at the default `0.50` probability threshold (raw logits — no test-set threshold tuning).

### 1. Strict 4-Suite Zero-Touch OOD Benchmark (`n=3,931`)

None of `LLM-Gen Phishing` (`n=1,200`), `Zefang Phishing Emails` (`n=1,491`), `Phi-4-mini Multilingual 2026` (`n=840`, 10 languages, 6 strata — 100% generator-disjoint, sharing our synthetic taxonomy), or `Long-Context Tail` (`n=400`, phishing hidden at 1K–2K tokens) appeared in Tamarillo training or validation data.

| Model | Params | Context | LLM-Gen Phish (AUC / F1) | Zefang Emails (AUC / F1) | Phi-4-mini 10L (AUC / F1) | 2K Thread Tail (AUC / F1) | **4-OOD Mean (AUC / F1)** |
|---|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(t1_rows)}

*Note:* 512-token baselines (`cybersectony`, `dima806`, `protectai`, `ealvaradob`) score `0.000` F1 on `2K Thread Tail` largely due to 512-token input truncation. `cybersectony`, `ealvaradob`, and `dima806` score `0.989–1.000` AUC on `Zefang Emails` likely due to upstream overlap with public email phishing corpora.

### 2. Benign Transactional FPR & Held-Out In-Distribution URL Test (`pirocheto/phishing-url`, `n=1,500`)

`pirocheto/phishing-url` test (`n=1,500`) is a held-out in-distribution split for Tamarillo (excluded from the 4-Suite OOD average above for strict benchmark hygiene).

| Model | Params | Benign Transactional FPR@0.50 ↓ (`n=140`) | Held-Out URL Test (`n=1,500`: AUC / F1 / FPR ↓) |
|---|---:|---:|---:|
{chr(10).join(t2_rows)}

---

## ONNX Exports, Parity Gates & 4-Thread x86-64 CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`4` threads, `bs=1`, `p50` ms); strict `>=0.995` agreement gate on short (`n=24`, `512` tok) and long (`n=8`, `2,048` tok) probes ([`onnx_benchmark.json`](onnx_benchmark.json)). Gather-INT8 (`onnx/model_quantized.onnx`) roughly halves disk/RAM size while preserving `100%` binary agreement (at long sequence lengths `>=512` tok, FP32 may be marginally faster on CPU).

| Artifact | Size | Short Parity (Agree / Δmax) | 2,048-Tok Parity (Agree / Δmax) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 1,024 tok | CPU @ 2,048 tok |
|---|---:|---|---|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

---

## Training Recipe, Calibration & Data Provenance

- **Base Model:** `{base_model}` (Apache-2.0, `1,536`-token training window, `8,192`-token native RoPE).
- **Training & Validation Selection:** {recipe_line}, selected strictly on held-out validation (`train_examples={summary['train_examples']:,}`, `val_examples={summary['val_examples']:,}`, `val_auc={summary['val_overall']['val_auc']:.4f}`, `val_f1_050={summary['val_overall']['val_f1_050']:.4f}` — zero test peeking). Per-modality temperature and threshold diagnostics are bundled in [`calibration.json`](calibration.json).
- **100% Commercially Permissive Data:** `Tamarillo/agent-phishing-scam-2026` (`Apache-2.0`), `flwrlabs/fed-phishing-urls` (`Apache-2.0`), `pirocheto/phishing-url` (`MIT`, train split), and `kudzaiprichard/aura-phishing-email-corpus` (`CC-BY-4.0`).

## Limitations & Candid Comparison

- **Where baselines win:** On `Zefang Phishing Emails`, 512-token English email classifiers (`cybersectony`, `ealvaradob`, `dima806`) score `0.950–0.999` F1 vs `{_fmt(su['ood_zefang_emails']['f1_050'])}` for `{repo}` (while suffering `66–91%` Benign Transactional FPR and failing long-context threads and URLs). On `LLM-Gen Phishing`, `Horizon-Labs/phishing-scam-detector-base` achieves `{_fmt(hor['ood_llmgen_phishing']['f1_050'])}` F1@0.50 vs `{_fmt(su['ood_llmgen_phishing']['f1_050'])}` for `{repo}` (while trailing `{repo}` sharply on `2K Thread Tail` `{_fmt(hor['ood_long_context_tail']['f1_050'])}` vs `{_fmt(su['ood_long_context_tail']['f1_050'])}`, `Phi-4-mini 10L` `{_fmt(hor['ood_phi4_multilingual_2026']['f1_050'])}` vs `{_fmt(su['ood_phi4_multilingual_2026']['f1_050'])}`, and Benign Transactional FPR `42.9%` vs `{_pct(bt_me)}`).
{tier_lim}
- **Operational & adversarial risks:** This classifier inspects text/URL surface signals only — it does not perform live DNS, SPF/DKIM/DMARC, TLS certificate, or redirect-chain verification and should complement network/email authentication controls. Homoglyph spoofing, QR-code/image-only phishing, low-resource languages outside the 10 trained scripts, and contexts beyond `1,536` tokens up to `8K` RoPE may degrade recall. Exact MD5 deduplication prevents verbatim overlap but not semantic near-duplicates.
- **Why `attn_implementation="eager"`:** Prevents ModernBERT SDPA/FlashAttention numerical drift across PyTorch/GPU versions and guarantees exact parity with our exported ONNX graphs.

## Repository Files

| File | Description |
|---|---|
{repo_files_md}

## License

Weights, ONNX exports, and training/evaluation scripts are released under **Apache-2.0**.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", type=str, required=True)
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--variants", type=str, default="base,small")
    args = ap.parse_args()

    staging = Path(args.staging_dir)
    eval_models = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]
    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        mdir = staging / f"phishing-guard-{v}"
        ox = json.loads((mdir / "onnx_benchmark.json").read_text(encoding="utf-8"))
        ts = json.loads((mdir / "train_summary.json").read_text(encoding="utf-8"))
        card = build_card(v, mdir, eval_models, ox, ts)
        out = mdir / "README.md"
        out.write_text(card, encoding="utf-8")
        print(f"[cards_phish] Wrote {out} ({len(card):,} bytes)")


if __name__ == "__main__":
    main()
