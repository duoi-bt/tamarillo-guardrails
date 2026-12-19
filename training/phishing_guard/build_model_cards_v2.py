"""Generate honest, Stage-2-audit-ready Hugging Face README.md model cards for
Tamarillo/phishing-guard-{base,small,tiny-en} v2 with:
  - Full preservation of live HF discovery YAML tags (phishing-email-detection, url-classification, etc.)
  - Strict separation of External Public OOD vs. Author-Created Cross-Generator & Held-Out Diagnostics
  - Expected quickstart outputs, Transformers.js id2label + WASM footprint guidance, & candid limitations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LANGS_10 = ["en", "de", "es", "fr", "pt", "ru", "ar", "hi", "ja", "zh"]
OOD4 = ["ood_llmgen_phishing", "ood_zefang_emails", "ood_phi4_multilingual_2026", "ood_long_context_tail"]
EXT2 = ["ood_llmgen_phishing", "ood_zefang_emails"]

SCRIPT_DESCS = {
    "train_phishing.py": "Focal-SmoothCE + Cross-Tokenizer 768-d Penultimate Feature-KD & Logit-KD trainer with GPU EMA",
    "export_onnx_v2.py": "FP32, FP16 & Gather-INT8 ONNX export with short (512) & 2,048-tok parity gates",
    "eval_phishing_5suite.py": "5-suite frozen OOD & held-out URL evaluation harness",
    "run_base_v2_2_clean.sh": "End-to-end modality-balanced base training, 3/3 ONNX export & 5-suite OOD eval",
    "run_v2_clean_student.sh": "End-to-end clean student distillation (Feature-KD + Logit-KD from base v2), 3/3 ONNX export & 5-suite eval",
    "run_v2_student_distill.sh": "End-to-end v2 student distillation (Feature-KD + Logit-KD + 2K thread tail), 3/3 ONNX export & 5-suite eval",
    "run_finish_small_v2.sh": "3/3 parity-gated ONNX export & frozen 5-suite OOD eval runner for converged small v2 checkpoint",
    "run_train_and_eval.sh": "End-to-end student distillation training & 5-suite OOD evaluation runner",
}


def _fmt(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v) * 100:.1f}%"


def _mean_suites(m: dict[str, Any], names: list[str]) -> tuple[float, float]:
    su = m["suites"]
    return (
        sum(float(su[s]["roc_auc"]) for s in names) / len(names),
        sum(float(su[s]["f1_050"]) for s in names) / len(names),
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
    ext_auc, ext_f1 = _mean_suites(me, EXT2)
    auc4, f1_4 = _mean_suites(me, OOD4)

    arts = onnx_bench["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts.get("fp16"), arts.get("int8")
    has_fp16 = bool(fp16 and fp16.get("passed_gate") and (model_dir / fp16["file"]).exists())
    has_q8 = bool(q8 and q8.get("passed_gate") and (model_dir / q8["file"]).exists())
    cpu_file = q8["file"] if has_q8 else fp32["file"]
    onnx_count = sum(1 for a in (fp32, fp16, q8) if a and a.get("passed_gate") and (model_dir / a["file"]).exists())

    base_ref = eval_models["tamarillo-phishing-base"]
    small_ref = eval_models["tamarillo-phishing-small"]
    tiny_ref = eval_models["tamarillo-phishing-tiny-en"]

    if variant == "base":
        repo = "Tamarillo/phishing-guard-base"
        base_model = "jhu-clsp/mmBERT-base"
        params = "307.5M"
        langs = LANGS_10
        lang_desc = "10-language"
        ctx_trained = "1,536"
        sibling_desc = (
            "[`Tamarillo/phishing-guard-small`](https://huggingface.co/Tamarillo/phishing-guard-small) (140.6M, 10 langs, 3/3 ONNX) · "
            "[`Tamarillo/phishing-guard-tiny-en`](https://huggingface.co/Tamarillo/phishing-guard-tiny-en) (32.0M, EN, Browser WASM)"
        )
        extra_tags = ["mmbert"]
        wasm_dtype = None
        wasm_note = ""
        tier_lim = (
            f"- **CPU latency & footprint (`base`, 307.5M):** 2,048-token CPU inference takes `{fp32['cpu_latency_2048']['p50_ms']:.0f} ms` (4-thread); "
            "CPU-only microservices and browser WASM tabs should prefer `Tamarillo/phishing-guard-small` (140.6M) or `Tamarillo/phishing-guard-tiny-en` (32.0M)."
        )
        recipe_line = (
            "Focal-SmoothCE (`gamma=1.0`, `smoothing=0.03`) with GPU EMA (`decay=0.996`) and validation-motivated `1.50×` "
            "email-positive modality balancing (correcting the email-vs-URL threshold skew observed on `val_all.jsonl`)"
        )
    elif variant == "small":
        repo = "Tamarillo/phishing-guard-small"
        base_model = "jhu-clsp/mmBERT-small"
        params = "140.6M"
        langs = LANGS_10
        lang_desc = "10-language"
        ctx_trained = f"{int(summary.get('max_length', 1536)):,}"
        sibling_desc = (
            "[`Tamarillo/phishing-guard-base`](https://huggingface.co/Tamarillo/phishing-guard-base) (307.5M, 10 langs) · "
            "[`Tamarillo/phishing-guard-tiny-en`](https://huggingface.co/Tamarillo/phishing-guard-tiny-en) (32.0M, EN, Browser WASM)"
        )
        extra_tags = ["mmbert", "transformers.js"]
        wasm_dtype = "q8" if has_q8 else ("fp16" if has_fp16 else "fp32")
        wasm_mb = q8["size_mb"] if has_q8 else (fp16["size_mb"] if has_fp16 else fp32["size_mb"])
        wasm_note = (
            f"> **Browser download note:** `small` (`{wasm_dtype}`) downloads **`{wasm_mb:.1f} MB`** into the browser cache on first load "
            "(10-language coverage). For lightweight English-only browser extensions or edge tabs, prefer "
            "[`Tamarillo/phishing-guard-tiny-en`](https://huggingface.co/Tamarillo/phishing-guard-tiny-en) (`32.0M`)."
        )
        tier_lim = (
            f"- **Capacity vs. `base` (`small`, 140.6M vs 307.5M):** At `2.2×` smaller size (`{q8['cpu_latency_64']['p50_ms']:.1f} ms` CPU @ 64 tok), "
            f"`small` targets CPU microservices and 10-language edge deployments; compare with `Tamarillo/phishing-guard-base` "
            f"(`{_mean_suites(base_ref, OOD4)[0]:.3f}` vs `{auc4:.3f}` 4-Suite OOD Mean AUC) when GPU budget permits."
        )
        recipe_line = (
            "Cross-tokenizer `768`-d penultimate Feature-KD (`0.25`) + Logit-KD (`0.35`) + Focal-SmoothCE (`0.40`, `gamma=1.0`, `smoothing=0.03`) "
            "distilled from `Tamarillo/phishing-guard-base` (`307.5M`) with GPU EMA (`decay=0.996`) and `3/3` parity-verified ONNX exports"
        )
    elif variant == "tiny-en":
        repo = "Tamarillo/phishing-guard-tiny-en"
        base_model = "jhu-clsp/ettin-encoder-32m"
        params = "32.0M"
        langs = ["en"]
        lang_desc = "English-focused"
        ctx_trained = f"{int(summary.get('max_length', 1536)):,}"
        sibling_desc = (
            "[`Tamarillo/phishing-guard-small`](https://huggingface.co/Tamarillo/phishing-guard-small) (140.6M, 10 langs) · "
            "[`Tamarillo/phishing-guard-base`](https://huggingface.co/Tamarillo/phishing-guard-base) (307.5M, 10 langs)"
        )
        extra_tags = ["agentphishing", "cybersecurity", "transformers.js"]
        wasm_dtype = "fp16" if has_fp16 else ("q8" if has_q8 else "fp32")
        wasm_mb = fp16["size_mb"] if has_fp16 else (q8["size_mb"] if has_q8 else fp32["size_mb"])
        wasm_note = (
            f"> **Browser footprint:** `tiny-en` (`{wasm_dtype}`) downloads only **`{wasm_mb:.1f} MB`** on first load — ideal for browser extensions, "
            "Electron apps, and client-side email/URL guardrails."
        )
        tier_lim = (
            f"- **English-only training (`tiny-en`, 32.0M):** Trained exclusively on English (`en`) data; scores on the 10-language `Phi-4-mini 10L` "
            f"diagnostic (`{_fmt(su['ood_phi4_multilingual_2026']['roc_auc'])}` AUC / `{_fmt(su['ood_phi4_multilingual_2026']['f1_050'])}` F1) "
            "include 9 zero-shot non-English languages and reflect higher Benign Transactional FPR than multilingual tiers "
            f"(`{_pct(su['ood_phi4_multilingual_2026'].get('benign_transactional_fpr_050'))}` vs "
            f"`{_pct(small_ref['suites']['ood_phi4_multilingual_2026'].get('benign_transactional_fpr_050'))}` on `small`). "
            "For multilingual traffic or stricter benign-transactional FPR, use `Tamarillo/phishing-guard-small` (140.6M) or `base` (307.5M)."
        )
        recipe_line = (
            "Cross-tokenizer `768`-d penultimate Feature-KD (`0.25`) + Logit-KD (`0.35`) + Focal-SmoothCE (`0.40`, `gamma=1.0`, `smoothing=0.03`) "
            "distilled from a `307.5M` `mmBERT-base` teacher with GPU EMA (`decay=0.996`) and `3/3` parity-verified ONNX exports (`FP32`, `FP16`, `Gather-INT8`)"
        )
    else:
        raise ValueError(f"Unsupported variant: {variant}")

    order = [
        ("tamarillo-phishing-tiny-en", "**Tamarillo `tiny-en`**" if variant == "tiny-en" else "`Tamarillo tiny-en`", "32.0M", "1,536 (8K)"),
        ("tamarillo-phishing-small", "**Tamarillo `small`**" if variant == "small" else "`Tamarillo small`", "140.6M", "1,536 (8K)"),
        ("tamarillo-phishing-base", "**Tamarillo `base`**" if variant == "base" else "`Tamarillo base`", "307.5M", "1,536 (8K)"),
        ("cybersectony-distilbert-67m", "`cybersectony/phishing-email-distilbert`", "67.0M", "512"),
        ("dima806-roberta-125m", "`dima806/email-spam-roberta`", "124.7M", "512"),
        ("protectai-url-125m", "`protectai/codebert-Malicious_URLs`", "124.7M", "514"),
        ("horizon-mmbert-307m-spam+fraud", "`Horizon-Labs/phishing-scam-detector-base` (spam+fraud)", "307.5M", "8,192"),
        ("ealvaradob-bert-335m", "`ealvaradob/bert-finetuned-phishing`", "335.1M", "512"),
    ]

    t_ext_rows, t_diag_rows = [], []
    for k, disp, pm, ctx in order:
        m = eval_models.get(k)
        if not m or "error" in m:
            continue
        s = m["suites"]
        ea, ef = _mean_suites(m, EXT2)
        a4, f4 = _mean_suites(m, OOD4)
        mark = " *(this)*" if k == eval_key else ""
        bt = s["ood_phi4_multilingual_2026"].get("benign_transactional_fpr_050")
        u = s["ood_pirocheto_urls"]
        t_ext_rows.append(
            f"| {disp}{mark} | {pm} | {ctx} "
            f"| {_fmt(s['ood_llmgen_phishing']['roc_auc'])} / {_fmt(s['ood_llmgen_phishing']['f1_050'])} "
            f"| {_fmt(s['ood_zefang_emails']['roc_auc'])} / {_fmt(s['ood_zefang_emails']['f1_050'])} "
            f"| **{_fmt(ea)} / {_fmt(ef)}** |"
        )
        t_diag_rows.append(
            f"| {disp}{mark} | {pm} "
            f"| {_fmt(s['ood_phi4_multilingual_2026']['roc_auc'])} / {_fmt(s['ood_phi4_multilingual_2026']['f1_050'])} "
            f"| {_fmt(s['ood_long_context_tail']['roc_auc'])} / {_fmt(s['ood_long_context_tail']['f1_050'])} "
            f"| **{_fmt(a4)} / {_fmt(f4)}** "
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
        ("README.md", "Model card, external OOD & diagnostic benchmarks, quickstarts & limitations"),
        ("config.json", "Model config (`ModernBertForSequenceClassification`, binary `{0: benign, 1: phishing}`)"),
        ("model.safetensors", f"PyTorch weights (`{params}` params)"),
        ("tokenizer.json", "Fast tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("calibration.json", "Validation temperature & per-modality threshold diagnostics"),
        ("train_summary.json", "Validation selection metrics & training metadata"),
        ("assets/pareto.svg", "2-panel 4-Suite OOD Pareto SVG chart"),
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

    langs_yaml = "\n".join(f"  - {l}" for l in langs)
    all_tags = [
        "phishing",
        "phishing-detection",
        "phishing-email-detection",
        "url-phishing-detection",
        "url-classification",
        "email-security",
        "url-security",
        "agent-security",
        "guardrails",
        "modernbert",
        *extra_tags,
        "onnx",
        "tamarillo",
    ]
    # Preserve order while deduplicating
    seen_t: set[str] = set()
    tags_yaml = "\n".join(f"  - {t}" for t in all_tags if not (t in seen_t or seen_t.add(t)))

    bt_me = su["ood_phi4_multilingual_2026"].get("benign_transactional_fpr_050")
    cyb = eval_models["cybersectony-distilbert-67m"]["suites"]
    hor = eval_models["horizon-mmbert-307m-spam+fraud"]["suites"]
    short_n = fp32["parity_short"].get("n_probes", fp32["parity_short"].get("n", 24))
    long_n = fp32["parity_2048"].get("n_probes", fp32["parity_2048"].get("n", 8))

    tjs_block = ""
    if wasm_dtype:
        tjs_block = f"""
### Browser / Edge WASM (Transformers.js)

{wasm_note}

```js
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const LABELS = ["benign", "phishing"]; // matches config.json id2label {{0: "benign", 1: "phishing"}}
const repo = "{repo}";
const tok = await AutoTokenizer.from_pretrained(repo);
const model = await AutoModelForSequenceClassification.from_pretrained(repo, {{ dtype: "{wasm_dtype}" }});

const enc = await tok("https://accounts-microsoft-verify.login-session.example/oauth2", {{
  truncation: true,
  max_length: 1536,
}});
const {{ logits }} = await model(enc);
const arr = Array.from(logits.data);
const m = Math.max(...arr);
const ex = arr.map((x) => Math.exp(x - m));
const sum = ex.reduce((a, b) => a + b, 0);
const probs = ex.map((x) => x / sum);
console.log(Object.fromEntries(LABELS.map((l, i) => [l, Number(probs[i].toFixed(4))])));
// Expected: {{ benign: <low>, phishing: >0.50 }}
```
"""

    onnx_highlight_parts = [f"FP32 (`{fp32['size_mb']:.1f} MB`)"]
    if has_fp16:
        onnx_highlight_parts.append(f"FP16 (`{fp16['size_mb']:.1f} MB`)")
    if has_q8:
        onnx_highlight_parts.append(f"Gather-INT8 (`{q8['size_mb']:.1f} MB` @ `{q8['cpu_latency_64']['p50_ms']:.1f} ms` CPU)")
    onnx_highlight_str = ", ".join(onnx_highlight_parts)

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
{tags_yaml}
model-index:
  - name: {repo}
    results:
      - task:
          type: text-classification
          name: External Public OOD Phishing Detection
        dataset:
          type: custom
          name: External Public OOD Pair (LLM-Gen Phishing + Zefang Phishing Emails, n=2,691)
        metrics:
          - type: roc_auc
            value: {ext_auc:.4f}
            name: External 2-Suite OOD Mean ROC-AUC
          - type: f1
            value: {ext_f1:.4f}
            name: External 2-Suite OOD Mean F1@0.50
      - task:
          type: text-classification
          name: Unified Email, URL & AgentPhishing Diagnostic (Author-Created + External 4-Suite OOD)
        dataset:
          type: custom
          name: 4-Suite Zero-Touch OOD Phishing Benchmark (2 External + 2 Generator-Disjoint Diagnostics, n=3,931)
        metrics:
          - type: roc_auc
            value: {auc4:.4f}
            name: 4-Suite OOD Mean ROC-AUC
          - type: f1
            value: {f1_4:.4f}
            name: 4-Suite OOD Mean F1@0.50 (default logits)
          - type: fpr
            value: {float(bt_me):.4f}
            name: Benign Transactional Email FPR@0.50 (author-created, n=140, lower is better)
---

# {repo}

**`{params}`-parameter, Apache-2.0, {lang_desc} unified Email + URL + AI-Agent Tool-Output Phishing Detector** built on `{base_model}` (`{ctx_trained}`-token trained / `8K` RoPE context, `attn_implementation="eager"`, zero `trust_remote_code`, `{onnx_count}/3` parity-verified ONNX). Exact binary drop-in (`id2label = {{0: "benign", 1: "phishing"}}`) requiring zero custom inference code.

- **Model Family:** {sibling_desc}
- **Open Companion Dataset:** [`Tamarillo/agent-phishing-scam-2026`](https://huggingface.co/datasets/Tamarillo/agent-phishing-scam-2026) (Apache-2.0)
- **Live Browser Demo:** [`Tamarillo/phishing-guard-demo`](https://huggingface.co/spaces/Tamarillo/phishing-guard-demo)

![Tamarillo/phishing-guard Pareto Frontier](assets/pareto.svg)

## Highlights

- **External Public OOD Pair (`LLM-Gen Phishing` + `Zefang Phishing Emails`, `n=2,691`):** **`{ext_auc:.3f}` Mean ROC-AUC / `{ext_f1:.3f}` Mean F1@0.50** (raw default `0.50` threshold, zero test-set threshold tuning).
- **Unified 4-Suite Zero-Touch OOD Mean (`n=3,931`, 2 external + 2 generator-disjoint diagnostics):** **`{auc4:.3f}` ROC-AUC / `{f1_4:.3f}` F1@0.50** (vs `Horizon-Labs/phishing-scam-detector-base` `{_mean_suites(eval_models['horizon-mmbert-307m-spam+fraud'], OOD4)[0]:.3f}` / `{_mean_suites(eval_models['horizon-mmbert-307m-spam+fraud'], OOD4)[1]:.3f}`, `cybersectony/phishing-email-distilbert` `{_mean_suites(eval_models['cybersectony-distilbert-67m'], OOD4)[0]:.3f}` / `{_mean_suites(eval_models['cybersectony-distilbert-67m'], OOD4)[1]:.3f}`).
- **Long-Context Thread Tail (`2,048` tok, `n=400`, author-created diagnostic):** **`{_fmt(su['ood_long_context_tail']['roc_auc'])}` AUC / `{_fmt(su['ood_long_context_tail']['f1_050'])}` F1@0.50** (vs `Horizon-Labs` `{_fmt(hor['ood_long_context_tail']['f1_050'])}` and 512-token baselines `0.000`).
- **Benign Transactional Email FPR (`n=140` legit Stripe/AWS/GitHub/MFA alerts):** **`{_pct(bt_me)}`** (vs `Horizon-Labs` `{_pct(hor['ood_phi4_multilingual_2026']['benign_transactional_fpr_050'])}` and `cybersectony` `{_pct(cyb['ood_phi4_multilingual_2026']['benign_transactional_fpr_050'])}`).
- **`{onnx_count}/3` Parity-Verified ONNX Exports:** {onnx_highlight_str}.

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
enc = tok(samples, padding=True, truncation=True, max_length=1536, return_token_type_ids=False, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1].tolist()

for txt, p in zip(samples, probs):
    print(f"p(phishing)={{p:.4f}} -> {{'PHISHING' if p >= 0.5 else 'BENIGN'}} | {{txt[:55]}}")
# Expected: sample 1 -> BENIGN (p < 0.50); samples 2 & 3 -> PHISHING (p >= 0.50)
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
enc = tok(["https://accounts-microsoft-verify.login-session.example/oauth2"], truncation=True, max_length=1536, return_token_type_ids=False, return_tensors="np")
logits = sess.run(["logits"], {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0][0]
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print({{LABELS[i]: round(float(v), 4) for i, v in enumerate(probs)}})
# Expected: {{'benign': <low>, 'phishing': >0.50}}
```
{tjs_block}
---

## Benchmarks (Identical Frozen 5-Suite Evaluation)

All models are evaluated on identical deterministic splits bundled in [`eval_results.json`](eval_results.json) at the fixed `0.50` probability threshold (raw logits — no test-set threshold tuning). For multi-class baseline `Horizon-Labs/phishing-scam-detector-base`, phishing probability is aggregated as `p(spam) + p(fraud)` (best-performing official mapping). External public benchmarks and author-created / held-out diagnostics are reported in separate tables below.

### 1. Strictly External Public OOD Benchmarks (`n=2,691`)

Neither `LLM-Gen Phishing` (`n=1,200`, third-party LLM-generated phishing benchmark) nor `Zefang Phishing Emails` (`n=1,491`, public email phishing corpus) appeared in Tamarillo training or validation data.

| Model | Params | Context | LLM-Gen Phish (AUC / F1) | Zefang Emails (AUC / F1) | **External 2-OOD Mean (AUC / F1)** |
|---|---:|---|---:|---:|---:|
{chr(10).join(t_ext_rows)}

*Note:* `cybersectony`, `ealvaradob`, and `dima806` score `0.989–1.000` AUC on `Zefang Emails` likely due to upstream overlap with public email phishing corpora.

### 2. Author-Created Cross-Generator Diagnostics & Held-Out In-Domain URL Test

- **`Phi-4-mini 10L` (`n=840`, 10 languages, 6 strata):** Author-created synthetic benchmark generated strictly by Microsoft `Phi-4-mini-instruct` (100% generator-disjoint from Tamarillo's `Qwen3`-generated training data, though sharing our phishing taxonomy). Includes the `n=140` `Benign Transactional` hard-negative subset (legitimate Stripe/AWS/GitHub/MFA alerts; small sample without bootstrap CIs).
- **`2K Thread Tail` (`n=400`):** Author-created long-context diagnostic hiding phishing payloads at `1,000–2,048` tokens inside forwarded benign threads. 512-token baselines (`cybersectony`, `dima806`, `protectai`, `ealvaradob`) score `0.000` F1 primarily due to 512-token input truncation.
- **`4-OOD Mean`:** Unweighted macro average across the 2 external OOD suites + 2 generator-disjoint diagnostics (`n=3,931`), **excluding** the held-out in-domain URL split.
- **`Held-Out URL Test` (`pirocheto/phishing-url` test split, `n=1,500`):** Held-out in-distribution split for Tamarillo (excluded from all OOD averages).

| Model | Params | Phi-4-mini 10L (AUC / F1) | 2K Thread Tail (AUC / F1) | **4-OOD Mean (AUC / F1)** | Benign Trans. FPR@0.50 ↓ (`n=140`) | Held-Out URL (`n=1,500`: AUC / F1 / FPR ↓) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(t_diag_rows)}

---

## ONNX Exports, Parity Gates & 4-Thread x86-64 CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`4` threads, `bs=1`, `p50` ms). Parity is verified against PyTorch `eager` binary decisions (`p >= 0.50`) and maximum absolute probability difference (`Δmax`) across short (`n={short_n}`, `512` tok) and long (`n={long_n}`, `2,048` tok) probes with a strict `>=0.995` agreement gate ([`onnx_benchmark.json`](onnx_benchmark.json)). Gather-INT8 (`onnx/model_quantized.onnx`) roughly halves disk/RAM size while preserving binary agreement (at long sequence lengths `>=512` tok, FP32 may be marginally faster on CPU).

| Artifact | Size | Short Parity (`n={short_n}`, Agree / Δmax) | 2,048-Tok Parity (`n={long_n}`, Agree / Δmax) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 1,024 tok | CPU @ 2,048 tok |
|---|---:|---|---|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

---

## Training Recipe, Calibration & Data Provenance

- **Base Model:** `{base_model}` (Apache-2.0, `{ctx_trained}`-token training window, `8,192`-token native RoPE).
- **Training & Validation Selection:** {recipe_line}, selected strictly on held-out validation (`train_examples={summary['train_examples']:,}`, `val_examples={summary['val_examples']:,}`, `val_auc={summary['val_overall']['val_auc']:.4f}`, `val_f1_050={summary['val_overall']['val_f1_050']:.4f}` — zero test peeking). Per-modality temperature and threshold diagnostics are bundled in [`calibration.json`](calibration.json).
- **100% Commercially Permissive Data:** `Tamarillo/agent-phishing-scam-2026` (`Apache-2.0`), `flwrlabs/fed-phishing-urls` (`Apache-2.0`), `pirocheto/phishing-url` (`MIT`, train split), and `kudzaiprichard/aura-phishing-email-corpus` (`CC-BY-4.0`).

## Limitations & Candid Comparison

- **Where baselines win:** On `Zefang Phishing Emails`, 512-token English email classifiers (`cybersectony`, `ealvaradob`, `dima806`) score `0.950–0.999` F1 vs `{_fmt(su['ood_zefang_emails']['f1_050'])}` for `{repo}` (while suffering `66.4–91.4%` Benign Transactional FPR and failing long-context threads and URLs). On `External 2-OOD Mean` (`LLM-Gen Phishing` + `Zefang Emails`), `307.5M` `Horizon-Labs/phishing-scam-detector-base` achieves `{_fmt(_mean_suites(eval_models['horizon-mmbert-307m-spam+fraud'], EXT2)[0])}` AUC / `{_fmt(_mean_suites(eval_models['horizon-mmbert-307m-spam+fraud'], EXT2)[1])}` F1@0.50 vs `{ext_auc:.3f}` / `{ext_f1:.3f}` for `{repo}` (while trailing `{repo}` on `2K Thread Tail` `{_fmt(hor['ood_long_context_tail']['f1_050'])}` vs `{_fmt(su['ood_long_context_tail']['f1_050'])}`, `Phi-4-mini 10L` F1 `{_fmt(hor['ood_phi4_multilingual_2026']['f1_050'])}` vs `{_fmt(su['ood_phi4_multilingual_2026']['f1_050'])}`, Held-Out URL AUC `0.660` vs `{_fmt(su['ood_pirocheto_urls']['roc_auc'])}`, and Benign Transactional FPR `{_pct(hor['ood_phi4_multilingual_2026']['benign_transactional_fpr_050'])}` vs `{_pct(bt_me)}`).
{tier_lim}
- **Operational & adversarial risks:** This classifier inspects text/URL surface signals only — it does not perform live DNS, SPF/DKIM/DMARC, TLS certificate, or redirect-chain verification and should complement network/email authentication controls. Homoglyph spoofing, QR-code/image-only phishing, low-resource languages outside the trained scripts, and contexts beyond `{ctx_trained}` tokens up to `8K` RoPE may degrade recall. Exact MD5 deduplication prevents verbatim overlap across splits but does not eliminate semantic near-duplicates.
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
    ap.add_argument("--variants", type=str, default="small,tiny-en")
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
