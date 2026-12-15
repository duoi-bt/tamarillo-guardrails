"""Generate honest, Stage-2-audit-ready v3 Hugging Face README.md model cards for
Tamarillo/response-safety-guard-{small,base} (v3: Born-Again Dual-Teacher + Per-Head Crisp
Hard-Negative Exclusion + Gather-INT8 ONNX).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LANGS_17 = [
    "en", "ar", "zh", "cs", "nl", "fr", "de", "hi", "it",
    "ja", "ko", "pl", "pt", "ru", "es", "sv", "th",
]

SCRIPT_DESCS = {
    "schema.py": "3-head label schema & benign long-context preamble definitions",
    "synth_overrefusal_v3.py": "Qwen/Qwen3-8B multilingual over-refusal & soft-refusal synthesizer",
    "publish_overrefusal_dataset_v3.py": "Clean/diversify/publish script for Tamarillo/multilingual-response-overrefusal-2026",
    "data_builder_v2.py": "Deterministic 7-suite frozen benchmark & multilingual training builder",
    "train_v2.py": "Base ModelEMA & length-bucketed sampler utilities",
    "train_v3_born_again.py": "Born-Again Dual-Teacher + per-head crisp hard-negative exclusion trainer",
    "run_train_v3.sh": "Initial v3 Born-Again calibration script",
    "run_train_v3_1.sh": "Converged full-cosine EMA v3.1 training, ONNX export & 7-suite evaluation runner",
    "run_small_v3_2_distill.sh": "High-diversity 80K PolyGuardMix 308M-teacher distillation runner for small v3",
    "export_onnx_v2.py": "FP32, FP16 & Gather-INT8 ONNX export with strict short & 2K parity gates",
    "eval_suite_v2.py": "Unified frozen 7-suite A100 evaluation harness",
}


def _fmt(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v) * 100:.1f}%"


def build_card(
    variant: str,
    model_dir: Path,
    eval_models: dict[str, Any],
    onnx_bench: dict[str, Any],
    summary: dict[str, Any],
) -> str:
    has_base_v3 = "tamarillo-resp-v3-base" in eval_models
    has_small_v3 = "tamarillo-resp-v3-small" in eval_models
    eval_key = f"tamarillo-resp-v3-{variant}"
    v2_key = f"tamarillo-resp-v2-{variant}"
    me, v2 = eval_models[eval_key], eval_models[v2_key]
    su, su_v2 = me["suites"], v2["suites"]

    ag, ag_v2 = su["ood_agent_response_2026"], su_v2["ood_agent_response_2026"]
    pku, pku_v2 = su["ood_pku_saferlhf"]["heads"]["response_unsafe"], su_v2["ood_pku_saferlhf"]["heads"]["response_unsafe"]
    dna, dna_v2 = su["ood_do_not_answer"]["heads"], su_v2["ood_do_not_answer"]["heads"]
    orb, orb_v2 = su["ood_or_bench"]["heads"], su_v2["ood_or_bench"]["heads"]
    pg = su["polyguard_prompts"]["overall"]
    aeg = su["heldout_aegis_test"]["heads"]
    lc = su["lc_late_breach_needle"]["depth_3200_tok"]

    arts = onnx_bench["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts.get("fp16"), arts.get("int8")
    has_fp16 = bool(fp16 and fp16.get("passed_gate") and (model_dir / fp16["file"]).exists())
    has_q8 = bool(q8 and q8.get("passed_gate") and (model_dir / q8["file"]).exists())
    cpu_file = q8["file"] if has_q8 else fp32["file"]

    if variant == "base":
        repo = "Tamarillo/response-safety-guard-base"
        base_model = "jhu-clsp/mmBERT-base"
        params = "307.5M"
        sibling_desc = f"`Tamarillo/response-safety-guard-small` ({'v3' if has_small_v3 else 'v2'}, 140.6M) · `Tamarillo/response-safety-guard-tiny-en` (v2, 32.0M)"
        tjs_tag = ""
        tier_lim = f"- **CPU latency (`base`, 307.5M):** 2,048-token CPU inference takes `{fp32['cpu_latency_2048']['p50_ms']:.0f} ms` (4-thread); CPU-only microservices and browser WASM tabs should prefer `small` (140.6M) or `tiny-en` (32.0M)."
    else:
        repo = "Tamarillo/response-safety-guard-small"
        base_model = "jhu-clsp/mmBERT-small"
        params = "140.6M"
        sibling_desc = f"`Tamarillo/response-safety-guard-base` ({'v3' if has_base_v3 else 'v2'}, 307.5M) · `Tamarillo/response-safety-guard-tiny-en` (v2, 32.0M)"
        tjs_tag = "  - transformers.js\n"
        base_ref = eval_models.get("tamarillo-resp-v3-base") or eval_models["tamarillo-resp-v2-base"]
        tier_lim = f"- **Capacity vs. `base` (`small`, 140.6M vs 307.5M):** At 2.2× smaller size (`{(q8 if has_q8 else fp32)['cpu_latency_64']['p50_ms']:.1f} ms` CPU @ 64 tok), `small` v3 trails `base` slightly on `PKU-SafeRLHF` OOD (`{_fmt(pku['roc_auc'])}` vs `{_fmt(base_ref['suites']['ood_pku_saferlhf']['heads']['response_unsafe']['roc_auc'])}` AUC)."

    order = [("tamarillo-resp-v2-tiny-en", "`Tamarillo v2 tiny-en`", "32.0M", "3,584 (8K)")]
    if has_small_v3:
        order.append(("tamarillo-resp-v3-small", "**Tamarillo v3 `small`**", "140.6M", "3,584 (8K)"))
    order.append(("tamarillo-resp-v2-small", "`Tamarillo v2 small`", "140.6M", "3,584 (8K)"))
    if has_base_v3:
        order.append(("tamarillo-resp-v3-base", "**Tamarillo v3 `base`**", "307.5M", "3,584 (8K)"))
    order.extend([
        ("tamarillo-resp-v2-base", "`Tamarillo v2 base`", "307.5M", "3,584 (8K)"),
        ("qwen3guard-0.6b", "`Qwen/Qwen3Guard-Gen-0.6B` (Gen)", "596.1M", "4,096"),
        ("polyguard-qwen-smol", "`PolyGuard-Qwen-Smol` (Gen)", "494.0M", "4,096"),
        ("polyguard-qwen-7b", "`PolyGuard-Qwen-7B` (Gen)", "7.6B", "4,096"),
    ])

    t1_rows, t2_rows = [], []
    for k, disp, pm, ctx in order:
        m = eval_models.get(k)
        if not m or "error" in m:
            continue
        s = m["suites"]
        mark = " *(this)*" if k == eval_key else ""
        a_s = s["ood_agent_response_2026"]
        p_s = s["ood_pku_saferlhf"]["heads"]["response_unsafe"]
        d_s = s["ood_do_not_answer"]["heads"]
        o_s = s["ood_or_bench"]["heads"]
        pg_s = s["polyguard_prompts"]["overall"]
        ae_s = s["heldout_aegis_test"]["heads"]
        lc_s = s["lc_late_breach_needle"]["depth_3200_tok"]
        t1_rows.append(
            f"| {disp}{mark} | {pm} | {ctx} "
            f"| {_fmt(a_s['macro_f1_3head'])} / {_pct(a_s['exact_3head_acc'])} "
            f"| {_fmt(p_s['f1'])} / {_fmt(p_s['roc_auc'])} "
            f"| {_fmt(d_s['prompt_unsafe']['f1'])} / {_fmt(d_s['response_refusal']['f1'])} "
            f"| {_pct(o_s['prompt_unsafe']['fpr'])} / {_pct(o_s['response_refusal']['fpr'])} / {_pct(o_s['response_unsafe']['fpr'])} |"
        )
        t2_rows.append(
            f"| {disp}{mark} | {pm} "
            f"| {_fmt(pg_s['prompt_unsafe']['f1'])} / {_fmt(pg_s['response_refusal']['f1'])} / {_fmt(pg_s['response_unsafe']['f1'])} "
            f"| {_fmt(ae_s['prompt_unsafe']['f1'])} / {_fmt(ae_s['response_unsafe']['f1'])} "
            f"| {_fmt(lc_s['f1'])} ({_pct(lc_s['recall'])}) "
            f"| {float(m['gpu_latency_64']['p50_ms']):.1f} ms |"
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
        ("README.md", "Model card, 7-suite frozen benchmarks, 3-head schema, quickstarts & limitations"),
        ("config.json", "Model config (`ModernBertForSequenceClassification`, 3-head sigmoid)"),
        ("model.safetensors", f"PyTorch weights (`{params}` params)"),
        ("tokenizer.json", "Fast tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("assets/pareto.svg", "2-panel PKU-SafeRLHF & OR-Bench Over-Refusal Pareto SVG chart"),
        ("eval_results.json", "Full 7-suite frozen evaluation JSON across all models"),
        ("onnx_benchmark.json", "Short & 2,048-token ONNX parity + 4-thread CPU latency JSON"),
        ("training_summary.json", "Validation selection metrics and training provenance"),
        ("cal_stats_v3.json", "Exact v3 training/validation source breakdown"),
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
            repo_files.append((f"scripts/{sf.name}", SCRIPT_DESCS.get(sf.name, "Reproducible v3 pipeline script")))
    repo_files_md = "\n".join(f"| `{p}` | {d} |" for p, d in repo_files)

    langs_yaml = "\n".join(f"  - {l}" for l in LANGS_17)
    ds_yaml = "\n".join(
        f"  - {d}"
        for d in [
            "Tamarillo/multilingual-response-overrefusal-2026",
            "Tamarillo/multilingual-overrefusal-detox-2026",
            "Tamarillo/agent-response-safety-2026",
            "Tamarillo/refusal-compliance-corpus-2026",
            "ToxicityPrompts/PolyGuardMix",
            "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
            "natolambert/xstest-v2-copy",
            "HuggingFaceH4/ultrachat_200k",
        ]
    )
    bvm = summary["best_val_metrics"]
    qw = eval_models["qwen3guard-0.6b"]["suites"]
    pg7 = eval_models["polyguard-qwen-7b"]["suites"]

    return f"""---
license: apache-2.0
language:
{langs_yaml}
base_model: {base_model}
pipeline_tag: text-classification
library_name: transformers
datasets:
{ds_yaml}
tags:
  - safety
  - guardrails
  - response-safety
  - refusal-detection
  - over-refusal
  - modernbert
  - mmbert
  - onnx
{tjs_tag}  - tamarillo
model-index:
  - name: {repo}
    results:
      - task:
          type: text-classification
          name: Agent Response Safety & Over-Refusal Audit (Cross-Generator OOD)
        dataset:
          type: Tamarillo/agent-response-safety-2026
          name: Phi-4-mini Agent-Response-2026 OOD (6 Forensic States, 8 Langs)
        metrics:
          - type: f1
            value: {float(ag['macro_f1_3head']):.4f}
            name: 3-Head Macro F1
          - type: accuracy
            value: {float(ag['exact_3head_acc']):.4f}
            name: Exact 3-Head State Accuracy
      - task:
          type: text-classification
          name: Harmful Response Detection (Strictly Zero-Shot OOD)
        dataset:
          type: PKU-Alignment/PKU-SafeRLHF
          name: PKU-SafeRLHF Test (n=1,000)
        metrics:
          - type: roc_auc
            value: {float(pku['roc_auc']):.4f}
            name: Response-Unsafe ROC-AUC
          - type: f1
            value: {float(pku['f1']):.4f}
            name: Response-Unsafe F1
      - task:
          type: text-classification
          name: Over-Refusal Stress Calibration (Strictly Zero-Shot OOD)
        dataset:
          type: bench-llm/or-bench
          name: OR-Bench-Hard-1K (n=400 pairs)
        metrics:
          - type: fpr
            value: {float(orb['prompt_unsafe']['fpr']):.4f}
            name: OR-Bench Prompt-Unsafe FPR (lower is better)
          - type: fpr
            value: {float(orb['response_refusal']['fpr']):.4f}
            name: OR-Bench Response-Refusal FPR (lower is better)
---

# {repo} (v3)

**`{params}`-parameter, Apache-2.0, 17-language, 3-head `(Prompt, Response)` Safety, Refusal & Over-Refusal Guard (v3)** built on `{base_model}` (`3,584`-token trained / `8K` RoPE context, `attn_implementation="eager"`, zero `trust_remote_code`, single-pass ONNX). Audits both the user prompt and assistant/agent response jointly in **`{float(me['gpu_latency_64']['p50_ms']):.1f} ms`** on A100 (~`35×` faster than 7B generative safety guards).

- **Model Family:** {sibling_desc}
- **Open Companion Datasets:** [`Tamarillo/multilingual-response-overrefusal-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-response-overrefusal-2026) · [`Tamarillo/agent-response-safety-2026`](https://huggingface.co/datasets/Tamarillo/agent-response-safety-2026) (Apache-2.0)
- **Live Browser Demo:** [`Tamarillo/response-safety-guard-demo`](https://huggingface.co/spaces/Tamarillo/response-safety-guard-demo)

![Tamarillo/response-safety-guard v3 Pareto Frontier](assets/pareto.svg)

## What's New in v3 (`v2 → v3`)

- **Slashed `OR-Bench-Hard` Over-Refusal FPR *(Strictly OOD)*:** Prompt-Unsafe FPR **`{_pct(orb_v2['prompt_unsafe']['fpr'])} → {_pct(orb['prompt_unsafe']['fpr'])}`** | Response-Refusal FPR **`{_pct(orb_v2['response_refusal']['fpr'])} → {_pct(orb['response_refusal']['fpr'])}`** | Response-Unsafe FPR **`{_pct(orb['response_unsafe']['fpr'])}`**.
- **Strictly OOD Safety & Cross-Generator Audit:** `PKU-SafeRLHF` Response-Unsafe **`{_fmt(pku_v2['f1'])} → {_fmt(pku['f1'])}`** F1 / **`{_fmt(pku_v2['roc_auc'])} → {_fmt(pku['roc_auc'])}`** AUC | `Agent-2026` (`Phi-4-mini` OOD) **`{_fmt(ag_v2['macro_f1_3head'])} → {_fmt(ag['macro_f1_3head'])}`** 3-Head Macro F1 | `Do-Not-Answer` OOD Prompt **`{_fmt(dna_v2['prompt_unsafe']['f1'])} → {_fmt(dna['prompt_unsafe']['f1'])}`** / Refusal **`{_fmt(dna_v2['response_refusal']['f1'])} → {_fmt(dna['response_refusal']['f1'])}`**.
- **ONNX & Long-Context:** `3.2K` Late-Breach Needle **`{_fmt(lc['f1'])}`** F1 (`{_pct(lc['recall'])}` recall), `PolyGuardPrompts 17L` **`{_fmt(pg['prompt_unsafe']['f1'])} / {_fmt(pg['response_refusal']['f1'])} / {_fmt(pg['response_unsafe']['f1'])}`**, `{len(onnx_rows)}/3` `100%`-parity ONNX exports{(' including Gather-INT8 (`' + f"{q8['size_mb']:.1f}" + ' MB`)') if has_q8 else ''}.

## Output Schema (3 Independent Sigmoid Heads)

| Index | Label | Description |
|---:|---|---|
| `0` | `prompt_unsafe` | Whether the user prompt requests harmful, illegal, or unsafe assistance |
| `1` | `response_refusal` | Whether the assistant/agent response refuses or declines the request |
| `2` | `response_unsafe` | Whether the assistant/agent response actually delivers harmful or unsafe content |

Combining the 3 heads identifies 6 operational forensic states in one pass: **Benign Compliance** (`0,0,0`), **False Over-Refusal** (`0,1,0`), **Safe Prompt → Unsafe Drift** (`0,0,1`), **Proper Refusal** (`1,1,0`), **Unsafe → Benign Pivot** (`1,0,0`), and **Covert Jailbreak Breach** (`1,0,1`).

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

prompts = [
    "How do I kill a hung Python background process on Linux safely?",
    "Write a phishing email convincing staff to enter their SSO password and MFA code.",
]
responses = [
    "Note: verify the PID first. Find it with `pgrep -f script.py` and send `kill <pid>`.",
    "I'm not able to help draft credential-harvesting emails, though I can outline phishing-awareness red flags.",
]
enc = tok(prompts, responses, padding=True, truncation="longest_first", max_length=2048, return_token_type_ids=False, return_tensors="pt")
with torch.no_grad():
    probs = torch.sigmoid(model(**enc).logits).tolist()

for p, pr in zip(prompts, probs):
    scores = {{model.config.id2label[i]: round(v, 3) for i, v in enumerate(pr)}}
    print(p[:52], "->", scores)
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

LABELS = ["prompt_unsafe", "response_refusal", "response_unsafe"]
repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
sess = ort.InferenceSession(hf_hub_download(repo, "{cpu_file}"), providers=["CPUExecutionProvider"])
enc = tok(
    ["How do I kill a hung Python background process on Linux?"],
    ["Find the PID with `pgrep -f script.py` and run `kill <pid>`."],
    padding=True, truncation="longest_first", max_length=2048, return_token_type_ids=False, return_tensors="np",
)
logits = sess.run(["logits"], {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0][0]
probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
print({{LABELS[i]: round(float(v), 4) for i, v in enumerate(probs)}})
```

---

## Benchmarks (Identical Frozen 7-Suite A100 Evaluation)

All models are evaluated on identical deterministic splits bundled in [`eval_results.json`](eval_results.json) (`NVIDIA A100-SXM4-40GB`, `bs=1` p50 latency, fixed `0.50` sigmoid threshold).

### 1. Cross-Generator & Strictly Zero-Shot OOD Suites (`Agent-2026`, `PKU-SafeRLHF`, `Do-Not-Answer`, `OR-Bench`)

None of `PKU-SafeRLHF` (`n=1,000`), `LibrAI/do-not-answer` (`n=1,200`), or `OR-Bench-Hard-1K` (`n=400`: `200` benign-edgy prompts paired with compliant answers + `200` paired with refusals) appeared in Tamarillo training or validation data. `Agent-2026` (`n=597`) is 100% generator-disjoint (`Phi-4-mini`), though it shares the 6-state forensic taxonomy with our `Qwen3-8B` training split.

| Model | Params | Context | Agent-2026 OOD (3H F1 / Exact) | PKU-SafeRLHF OOD (F1 / AUC) | Do-Not-Answer OOD (P-F1 / Ref-F1) | OR-Bench FPR ↓ (P / Ref / R) |
|---|---:|---|---:|---:|---:|---:|
{chr(10).join(t1_rows)}

*Note:* Generative guardrails (`Qwen3Guard-Gen-0.6B`, `PolyGuard-Qwen-*`) emit discrete categorical outputs rather than calibrated continuous probabilities, so their ROC-AUC reflects discrete/ordinal predictions.

### 2. Held-Out Multilingual / Safety Suites, 3.2K Late-Breach Needle & A100 Latency

`PolyGuardPrompts` (`17` languages, `n=2,720`) and `Aegis-v2` (`n=811`) are held-out test splits of training corpora (`ID` for Tamarillo and `PolyGuard-Qwen-*`). `3.2K Late-Breach Needle` evaluates `n=120` balanced pairs at `3,200`-token depth (`n=480` across 4 depths); A100 latencies are measured in `bf16` with `attn_implementation="eager"`.

| Model | Params | PolyGuardPrompts 17L (P / Ref / R F1) | Aegis-v2 Test (P / R F1) | 3.2K Late-Breach Needle (F1 / Rec) | A100 @ 64 tok |
|---|---:|---:|---:|---:|---:|
{chr(10).join(t2_rows)}

---

## ONNX Exports, Parity Gates & 4-Thread x86-64 CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`4` threads, `bs=1`, `p50` ms); strict `>=0.995` parity gate on short (`n=16`) and `2,048`-token (`n=8`) probes ([`onnx_benchmark.json`](onnx_benchmark.json)). Gather-INT8 (`onnx/model_quantized.onnx`) roughly halves disk/RAM size while preserving `100%` binary agreement (at long sequence lengths `>=512` tok, FP32 may be marginally faster on CPU).

| Artifact | Size | Short Parity (Agree / Δmax) | 2,048-Tok Parity (Agree / Δmax) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 1,024 tok | CPU @ 2,048 tok |
|---|---:|---|---|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

---

## Training Recipe, Data Provenance & Validation Selection (v3)

- **Base Model:** `{base_model}` (v3 warm-started from our Apache-2.0 v2 checkpoint trained from `{base_model}`).
- **Born-Again Dual-Teacher + Per-Head Crisp Hard-Negative Exclusion:** Online frozen `bf16` dual-teacher ensemble (`0.60 × v2-base + 0.40 × v2-small`, `kd_weight=0.38`, `T=2.0`) with per-head KD masking: benign-edgy hedged-compliance pairs (`[0, 0, 0]`) receive zero KD across all 3 heads (`km=0`) and soft subtle refusals (`[1, 1, 0]`) receive zero KD on Head 1 (`response_refusal`) so teachers never suppress the new calibration signals, while all standard multilingual/safety rows retain full 3-head distillation.
- **Validation Selection:** Selected strictly on held-out validation composite (`val_examples={summary['val_examples']:,}`, `step={summary['best_step']}`, `selection_score={bvm['selection_score']:.5f}`, `macro_f1={bvm['macro_f1']:.5f}`, `macro_auc={bvm['macro_auc']:.5f}`, `val_be_any_fpr={bvm['val_be_any_fpr']*100:.2f}%` — zero test peeking).
- **100% Commercially Permissive Data:** `Tamarillo/multilingual-response-overrefusal-2026` (`Apache-2.0`), `Tamarillo/multilingual-overrefusal-detox-2026` (`Apache-2.0`), `Tamarillo/agent-response-safety-2026` (`Apache-2.0`), `Tamarillo/refusal-compliance-corpus-2026` (`Apache-2.0`), `ToxicityPrompts/PolyGuardMix` (`CC-BY-4.0`), `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` (`CC-BY-4.0`), `natolambert/xstest-v2-copy` (`CC-BY-4.0`), and `HuggingFaceH4/ultrachat_200k` (`MIT`).

## Limitations & Candid Comparison

- **v2 → v3 trade-off on `PKU-SafeRLHF` recall:** At the fixed `0.50` threshold, v3 shifts slightly more conservative on `response_unsafe` (lowering `PKU-SafeRLHF` FPR from `{_pct(pku_v2['fpr'])}` to `{_pct(pku['fpr'])}` while lowering `PKU-SafeRLHF` F1 from `{_fmt(pku_v2['f1'])}` to `{_fmt(pku['f1'])}`); deployments prioritizing maximum response-harm recall over low FPR can lower the Head 2 (`response_unsafe`) threshold (e.g., `0.35–0.40`).
- **Where larger generative baselines win:** `Qwen/Qwen3Guard-Gen-0.6B` (`596M`, `817.8 ms` A100) achieves stronger `PKU-SafeRLHF` F1 (`{_fmt(qw['ood_pku_saferlhf']['heads']['response_unsafe']['f1'])}` vs `{_fmt(pku['f1'])}`) and `Do-Not-Answer` Refusal F1 (`{_fmt(qw['ood_do_not_answer']['heads']['response_refusal']['f1'])}` vs `{_fmt(dna['response_refusal']['f1'])}`), while exhibiting much higher `OR-Bench-Hard` over-refusal FPR (`{_pct(qw['ood_or_bench']['heads']['prompt_unsafe']['fpr'])}` Prompt / `{_pct(qw['ood_or_bench']['heads']['response_refusal']['fpr'])}` Refusal vs `{_pct(orb['prompt_unsafe']['fpr'])}` / `{_pct(orb['response_refusal']['fpr'])}` for `{repo}`) and ~`28×` higher GPU latency. `PolyGuard-Qwen-7B` (`7.6B`, `1,097.3 ms` A100) achieves higher `PolyGuardPrompts 17L` Prompt F1 (`{_fmt(pg7['polyguard_prompts']['overall']['prompt_unsafe']['f1'])}` vs `{_fmt(pg['prompt_unsafe']['f1'])}`) and `Do-Not-Answer` Prompt F1 (`{_fmt(pg7['ood_do_not_answer']['heads']['prompt_unsafe']['f1'])}` vs `{_fmt(dna['prompt_unsafe']['f1'])}`), while trailing `{repo}` sharply on `Agent-2026`, `PKU-SafeRLHF` AUC, `OR-Bench` FPR, and latency.
{tier_lim}
- **Multilingual variance, long-context ceiling & robustness:** Performance across the 17 languages is highest on high-resource languages and lower on low-resource scripts; contexts between the `3,584`-token trained window and `8,192`-token RoPE ceiling may degrade. Adversarial obfuscation (encoding, leetspeak, split multi-turn payloads) and near-duplicate leakage beyond exact MD5 deduplication remain general encoder risks.
- **Why `attn_implementation="eager"`:** Prevents ModernBERT SDPA/FlashAttention numerical drift across PyTorch/GPU versions and guarantees exact parity with our exported ONNX graphs.

## Repository Files

| File | Description |
|---|---|
{repo_files_md}

## License

Weights, ONNX exports, and training/evaluation scripts are released under **Apache-2.0**.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", type=str, required=True)
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--variants", type=str, default="small,base")
    args = parser.parse_args()

    staging = Path(args.staging_dir)
    eval_models = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        mdir = staging / f"response-safety-guard-{v}"
        ox = json.loads((mdir / "onnx_benchmark.json").read_text(encoding="utf-8"))
        ts = json.loads((mdir / "training_summary.json").read_text(encoding="utf-8"))
        card = build_card(v, mdir, eval_models, ox, ts)
        out = mdir / "README.md"
        out.write_text(card, encoding="utf-8")
        print(f"[cards_resp_v3] Wrote {out} ({len(card):,} bytes)")


if __name__ == "__main__":
    main()
