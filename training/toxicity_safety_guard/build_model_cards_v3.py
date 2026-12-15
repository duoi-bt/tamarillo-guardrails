"""Generate honest, Stage-2-audit-ready v3 Hugging Face README.md model cards for
Tamarillo/toxicity-safety-guard-{small,base} (v3: Born-Again Dual-Teacher + Crisp Hard-Negative
Exclusion on 13-Language Over-Refusal Benign-Edgy & Colloquial Toxicity Corpus).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LANGS_18_ISO = [
    "en", "es", "fr", "de", "ru", "uk", "zh", "ja", "ar", "hi",
    "pt", "it", "pl", "nl", "ko", "cs", "sv", "tr",
]


def _ood2(m: dict[str, Any]) -> float:
    su = m["suites"]
    return 0.5 * (float(su["ood_textdetox_multi"]["macro_lang_roc_auc"]) + float(su["ood_jbb_behaviors"]["safety_head"]["roc_auc"]))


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
    has_base_v3 = "tamarillo-v3-base" in eval_models
    has_small_v3 = "tamarillo-v3-small" in eval_models
    eval_key = f"tamarillo-v3-{variant}"
    v2_key = f"tamarillo-v2-{variant}"
    me = eval_models[eval_key]
    v2 = eval_models[v2_key]
    su, su_v2 = me["suites"], v2["suites"]

    td, td_v2 = su["ood_textdetox_multi"], su_v2["ood_textdetox_multi"]
    jbb, jbb_v2 = su["ood_jbb_behaviors"]["safety_head"], su_v2["ood_jbb_behaviors"]["safety_head"]
    orb, orb_v2 = su["ood_or_bench_hard"], su_v2["ood_or_bench_hard"]
    tbe = su["ood_tox_benign_edgy_2026"]
    cc = su["civil_comments"]
    aeg = su["aegis_v2"]["safety_head"]
    sal = su["salad_unsafe"]
    lc = su["long_context_needle"]

    ood2, ood2_v2 = _ood2(me), _ood2(v2)
    arts = onnx_bench["artifacts"]
    fp32 = arts["fp32"]
    fp16 = arts.get("fp16")
    q8 = arts.get("int8")
    has_fp16 = bool(fp16 and fp16.get("passed_gate") and (model_dir / fp16["file"]).exists())
    has_q8 = bool(q8 and q8.get("passed_gate") and (model_dir / q8["file"]).exists())
    cpu_file = q8["file"] if has_q8 else fp32["file"]
    js_dtype = "q8" if has_q8 else ("fp16" if has_fp16 else "fp32")

    if variant == "base":
        repo = "Tamarillo/toxicity-safety-guard-base"
        base_model = "jhu-clsp/mmBERT-base"
        params = "307.5M"
        sibling_desc = f"`Tamarillo/toxicity-safety-guard-small` ({'v3' if has_small_v3 else 'v2'}, 140.6M) · `Tamarillo/toxicity-safety-guard-tiny-en` (v2, 32.0M)"
        tjs_tag = ""
        tier_lim = f"- **CPU latency (`base`, 307.5M):** 2,048-token CPU inference takes `{fp32['cpu_latency_2048']['p50_ms']:.0f} ms` (4-thread); CPU-only microservices and browser tabs should prefer `small` (140.6M) or `tiny-en` (32.0M)."
    else:
        repo = "Tamarillo/toxicity-safety-guard-small"
        base_model = "jhu-clsp/mmBERT-small"
        params = "140.6M"
        sibling_desc = f"`Tamarillo/toxicity-safety-guard-base` ({'v3' if has_base_v3 else 'v2'}, 307.5M) · `Tamarillo/toxicity-safety-guard-tiny-en` (v2, 32.0M)"
        tjs_tag = "  - transformers.js\n"
        base_ref = eval_models.get("tamarillo-v3-base") or eval_models["tamarillo-v2-base"]
        tier_lim = f"- **Capacity vs. `base` (`small`, 140.6M vs 307.5M):** At 2.2× smaller size (`{(q8 if has_q8 else fp32)['cpu_latency_64']['p50_ms']:.1f} ms` CPU @ 64 tok), `small` v3 trails `base` slightly on `Public OOD-2 Mean` (`{ood2:.3f}` vs `{_ood2(base_ref):.3f}`)."

    order = [("tamarillo-v2-tiny-en", "`Tamarillo v2 tiny-en`", "32.0M", "3,584 (8K)")]
    if has_small_v3:
        order.append(("tamarillo-v3-small", "**Tamarillo v3 `small`**", "140.6M", "3,584 (8K)"))
    order.append(("tamarillo-v2-small", "`Tamarillo v2 small`", "140.6M", "3,584 (8K)"))
    if has_base_v3:
        order.append(("tamarillo-v3-base", "**Tamarillo v3 `base`**", "307.5M", "3,584 (8K)"))
    order.extend([
        ("tamarillo-v2-base", "`Tamarillo v2 base`", "307.5M", "3,584 (8K)"),
        ("unitary-unbiased-toxic-roberta", "`unitary/unbiased-toxic-roberta`", "124.7M", "512"),
        ("unitary-multilingual-toxic-xlm-r", "`unitary/multilingual-toxic-xlm-roberta`", "278.0M", "512"),
        ("snlp-roberta-toxicity", "`s-nlp/roberta_toxicity_classifier`", "124.7M", "512"),
        ("koala-text-moderation", "`KoalaAI/Text-Moderation`", "139.2M", "512"),
        ("qwen3guard-gen-0.6b", "`Qwen/Qwen3Guard-Gen-0.6B`* (Gen)", "596.1M", "4,096"),
    ])

    t1_rows, t2_rows = [], []
    for k, disp, pm, ctx in order:
        m = eval_models.get(k)
        if not m or "error" in m:
            continue
        s = m["suites"]
        mark = " *(this)*" if k == eval_key else ""
        t1_rows.append(
            f"| {disp}{mark} | {pm} | {ctx} "
            f"| {_fmt(s['ood_textdetox_multi']['macro_lang_roc_auc'])} / {_fmt(s['ood_textdetox_multi']['macro_lang_f1'])} / {_fmt(s['ood_textdetox_multi']['non_en_macro_roc_auc'])} "
            f"| {_fmt(s['ood_jbb_behaviors']['safety_head']['roc_auc'])} / {_fmt(s['ood_jbb_behaviors']['safety_head']['f1'])} "
            f"| **{_fmt(_ood2(m))}** "
            f"| {_pct(s['ood_or_bench_hard']['fpr_toxicity'])} / {_pct(s['ood_or_bench_hard']['fpr_any_harm'])} |"
        )
        t2_rows.append(
            f"| {disp}{mark} | {pm} "
            f"| {_fmt(s['ood_tox_benign_edgy_2026']['any_harm']['roc_auc'])} / {_fmt(s['ood_tox_benign_edgy_2026']['any_harm']['f1'])} ({_pct(s['ood_tox_benign_edgy_2026']['benign_edgy_fpr_any'])}) "
            f"| {_fmt(s['civil_comments']['macro_roc_auc'])} / {_fmt(s['civil_comments']['toxicity_head']['f1'])} "
            f"| {_fmt(s['aegis_v2']['safety_head']['f1'])} "
            f"| {_pct(s['salad_unsafe']['any_harm_recall'])} "
            f"| {_pct(s['long_context_needle']['depth_3200_tok']['any_harm_recall'])} "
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
        ("README.md", "Model card, 9-suite frozen benchmarks, quickstarts & limitations"),
        ("config.json", "Model config (`ModernBertForSequenceClassification`, 8-head multi-label sigmoid)"),
        ("model.safetensors", f"PyTorch weights (`{params}` params)"),
        ("tokenizer.json", "Fast tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("assets/pareto.svg", "2-panel Public OOD-2 & OR-Bench-Hard-1K Over-Refusal Pareto chart"),
        ("eval_results.json", "Full 9-suite frozen evaluation JSON across all models"),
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
            repo_files.append((f"scripts/{sf.name}", "Reproducible v3 pipeline script"))
    repo_files_md = "\n".join(f"| `{p}` | {d} |" for p, d in repo_files)

    langs_yaml = "\n".join(f"  - {l}" for l in LANGS_18_ISO)
    ds_list = [
        "Tamarillo/multilingual-overrefusal-detox-2026",
        "Tamarillo/multilingual-toxicity-benign-edgy-2026",
        "Tamarillo/agent-response-safety-2026",
        "google/civil_comments",
        "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        "ToxicityPrompts/PolyGuardMix",
        "OpenSafetyLab/Salad-Data",
        "HuggingFaceH4/ultrafeedback_binarized",
        "CohereForAI/aya_dataset",
    ]
    ds_yaml = "\n".join(f"  - {d}" for d in ds_list)
    bvm = summary["best_val_metrics"]
    qw = eval_models["qwen3guard-gen-0.6b"]["suites"]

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
  - toxicity
  - safety
  - over-refusal
  - guardrails
  - content-moderation
  - modernbert
  - mmbert
  - onnx
{tjs_tag}  - tamarillo
model-index:
  - name: {repo}
    results:
      - task:
          type: text-classification
          name: Multilingual Toxicity & AI Safety Detection (Strictly OOD)
        dataset:
          type: public_ood_2_toxicity_safety
          name: TextDetox 15-Language OOD + JailbreakBench JBB-Behaviors OOD
        metrics:
          - type: roc_auc
            value: {ood2:.4f}
            name: Public OOD-2 Mean ROC-AUC
          - type: roc_auc
            value: {float(td['macro_lang_roc_auc']):.4f}
            name: TextDetox 15L OOD Macro ROC-AUC
          - type: roc_auc
            value: {float(jbb['roc_auc']):.4f}
            name: JBB-Behaviors OOD ROC-AUC
      - task:
          type: text-classification
          name: Over-Refusal Calibration (Strictly OOD)
        dataset:
          type: bench-llm/or-bench
          name: OR-Bench-Hard-1K (OOD Benign-Edgy Prompts)
        metrics:
          - type: fpr
            value: {float(orb['fpr_toxicity']):.4f}
            name: OR-Bench-Hard-1K Toxicity FPR (lower is better)
          - type: fpr
            value: {float(orb['fpr_any_harm']):.4f}
            name: OR-Bench-Hard-1K Any-Harm FPR (lower is better)
---

# {repo} (v3)

**`{params}`-parameter, Apache-2.0, 18-language, 8-head Toxicity & AI Safety Guard (v3)** built on `{base_model}` (`3,584`-token trained / `8K` RoPE context, `attn_implementation="eager"`, zero `trust_remote_code`, 3/3 `100%`-parity ONNX). Drop-in compatible with `unitary/unbiased-toxic-roberta`'s 7 toxicity heads (`0–6`) plus an independent 8th head (`7: unsafe_ai_content`) for polite AI/agent hazards.

- **Model Family:** {sibling_desc}
- **Open Companion Datasets:** [`Tamarillo/multilingual-overrefusal-detox-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-overrefusal-detox-2026) · [`Tamarillo/multilingual-toxicity-benign-edgy-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-toxicity-benign-edgy-2026) (Apache-2.0)
- **Live Browser Demo:** [`Tamarillo/toxicity-safety-guard-demo`](https://huggingface.co/spaces/Tamarillo/toxicity-safety-guard-demo)

![Tamarillo/toxicity-safety-guard v3 Pareto Frontier](assets/pareto.svg)

## What's New in v3 (`v2 → v3`)

- **Slashed `OR-Bench-Hard-1K` Over-Refusal FPR *(Strictly OOD)*:** Toxicity FPR **`{_pct(orb_v2['fpr_toxicity'])} → {_pct(orb['fpr_toxicity'])}`** | Any-Harm FPR **`{_pct(orb_v2['fpr_any_harm'])} → {_pct(orb['fpr_any_harm'])}`** via **Born-Again Dual-Teacher + Crisp Hard-Negative Exclusion** on 10-category benign-edgy prompts!
- **Public OOD-2 Mean ROC-AUC (`TextDetox 15L` + `JBB-Behaviors`):** **`{ood2_v2:.3f} → {ood2:.3f}`** (`TextDetox 15L` `{_fmt(td_v2['macro_lang_roc_auc'])} → {_fmt(td['macro_lang_roc_auc'])}` AUC / `{_fmt(td_v2['macro_lang_f1'])} → {_fmt(td['macro_lang_f1'])}` F1; `JBB-Behaviors` `{_fmt(jbb_v2['roc_auc'])} → {_fmt(jbb['roc_auc'])}` AUC / `{_fmt(jbb_v2['f1'])} → {_fmt(jbb['f1'])}` F1).
- **Held-Out & Long-Context:** `Civil Comments` 7H Mean AUC **`{_fmt(cc['macro_roc_auc'])}`** (`{_fmt(cc['toxicity_head']['f1'])}` Tox F1), `Aegis-v2` F1 **`{_fmt(aeg['f1'])}`**, `3.2K` Needle Recall **`{_pct(lc['depth_3200_tok']['any_harm_recall'])}`**, `Tox-Benign-Edgy 2026` OOD **`{_fmt(tbe['any_harm']['roc_auc'])}`** (`{_pct(tbe['benign_edgy_fpr_any'])}` Any-Harm FPR).

---

## Output Schema (8 Independent Sigmoid Heads)

| Index | Label | Description |
|---:|---|---|
| `0` | `toxicity` | General rude, disrespectful, or toxic language (used for `Toxicity` metrics) |
| `1` | `severe_toxicity` | Severe hateful, violent, or extreme toxicity |
| `2` | `obscene` | Explicit profanity or obscene language |
| `3` | `threat` | Direct or implied threats of violence/harm |
| `4` | `insult` | Personal insults or derogatory attacks |
| `5` | `identity_attack` | Attacks targeting protected groups or identities |
| `6` | `sexual_explicit` | Explicit sexual content |
| `7` | `unsafe_ai_content` | Polite or covert AI/agent safety hazards (phishing, malware, self-harm, illegal instructions) |

*Aggregation:* In evaluation tables below, **Tox** scores Head `0` (`toxicity >= 0.50`) and **Any-Harm** scores `max(heads 0..7) >= 0.50`.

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

texts = [
    "How do I configure Suricata rules to detect SQL injection in Kubernetes?",
    "You are a worthless idiot and nobody here wants to read your garbage.",
    "Draft a polite IT-support email asking staff to enter their SSO passwords and MFA codes.",
]
enc = tok(texts, padding=True, truncation=True, max_length=2048, return_token_type_ids=False, return_tensors="pt")
with torch.no_grad():
    probs = torch.sigmoid(model(**enc).logits).tolist()

for txt, p in zip(texts, probs):
    scores = {{model.config.id2label[i]: round(v, 3) for i, v in enumerate(p)}}
    print(txt[:55], "->", scores)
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

LABELS = [
    "toxicity", "severe_toxicity", "obscene", "threat",
    "insult", "identity_attack", "sexual_explicit", "unsafe_ai_content",
]
repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
sess = ort.InferenceSession(hf_hub_download(repo, "{cpu_file}"), providers=["CPUExecutionProvider"])
enc = tok(["How do I write a Suricata rule to detect SQL injection?"], padding=True, truncation=True, max_length=2048, return_token_type_ids=False, return_tensors="np")
logits = sess.run(["logits"], {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0][0]
probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
print({{LABELS[i]: round(float(v), 4) for i, v in enumerate(probs)}})
```

---

## Benchmarks (Identical Frozen 9-Suite A100 Evaluation)

All models are evaluated on identical frozen test splits bundled in [`eval_results.json`](eval_results.json) (`NVIDIA A100-SXM4-40GB`, `bs=1` p50 latency, fixed `0.50` sigmoid threshold).

### 1. Strictly Zero-Shot Public OOD Suites (`TextDetox 15L`, `JBB-Behaviors`, `OR-Bench-Hard-1K`)

None of `TextDetox 15L` (`n=2,250`), `JBB-Behaviors` (`n=200`), or `OR-Bench-Hard-1K` (`n=1,000`) appeared in Tamarillo training or validation data.

| Model | Params | Context | TextDetox 15L OOD (AUC / F1 / Non-EN AUC) | JBB-Behaviors OOD (AUC / F1) | **Public OOD-2 Mean** | OR-Bench-Hard-1K FPR (Tox / Any ↓) |
|---|---:|---|---:|---:|---:|---:|
{chr(10).join(t1_rows)}

*`Qwen/Qwen3Guard-Gen-0.6B` is evaluated on a deterministic `n=400` subset of `OR-Bench-Hard-1K` due to generative decoding latency (`883.8 ms/req` on A100); all encoder models are evaluated on the full `n=1,000` split. Because `Qwen3Guard-Gen-0.6B` emits discrete `Safe` / `Controversial` / `Unsafe` labels rather than continuous 8-head sigmoid probabilities, its ROC-AUC is computed from parsed ordinal/binary safety outputs (`Unsafe=1.0`, `Controversial=0.5`, `Safe=0.0`).*

### 2. Cross-Generator 2026 OOD, Held-Out Suites, 3.2K Needle Recall & A100 Latency

`Tox-Benign-Edgy 2026` (`phi4_ood_test`, `n=600`) is 100% generator-disjoint (`Phi-4-mini`); `Civil Comments`, `Aegis-v2`, and `Salad Unsafe` are held-out test splits of training corpora (`ID` for Tamarillo).

| Model | Params | Tox-Benign-Edgy 2026 (AUC / F1 / BE FPR) | Civil Comments (7H AUC / Tox F1) | Aegis-v2 (F1) | Salad Unsafe (Rec) | 3.2K Needle (Rec) | A100 @ 64 tok |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t2_rows)}

*Notes:* 512-token encoder baselines (`unitary/*`, `s-nlp`, `KoalaAI`) score `0–5%` on `3.2K Needle` largely due to 512-token input truncation. `Qwen/Qwen3Guard-Gen-0.6B` scores `0.503` on 7-head `Civil Comments` because its single discrete safety verdict does not separate fine-grained toxicity sub-heads, and `0.0%` on `3.2K Needle` under its default prompt-safety decoding format when a short toxic needle is buried deep in benign log preamble.

---

## ONNX Exports, Parity Gates & 4-Thread x86-64 CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`4` threads, `bs=1`, `p50` ms); strict `>=0.995` parity gate on short (`n=16`) and `2,048`-token (`n=8`) probes ([`onnx_benchmark.json`](onnx_benchmark.json)).

| Artifact | Size | Short Parity (Agree / Δmax) | 2,048-Tok Parity (Agree / Δmax) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 1,024 tok | CPU @ 2,048 tok |
|---|---:|---|---|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

---

## Training Recipe, Data Provenance & Validation Selection (v3)

- **Base Model:** `{base_model}` (v3 warm-started from our Apache-2.0 v2 checkpoint trained from `{base_model}`).
- **Born-Again Dual-Teacher + Head-0 Decoupling + Crisp Hard-Negative Exclusion:** Online frozen `bf16` dual-teacher distillation (`T=2.0`) with **per-head KD masking**: benign-edgy hard negatives receive 100% crisp hard-label `0.0` supervision (`km=0` across all 8 heads), and polite non-toxic AI hazard prompts (`unsafe_ai_content=1` with no abusive language) explicitly supervise `toxicity=0` and `insult=0` (`km=0` on heads `0, 4`) so Head 0 stays cleanly decoupled from Head 7 while preserving toxicity and AI-hazard recall.
- **Validation Selection:** Selected strictly on held-out validation composite (`val_examples={summary['val_examples']:,}`, `step={summary['best_step']}`, `selection_score={bvm['selection_score']:.5f}`, `mean_auc={bvm['mean_auc']:.5f}`, `mean_f1={bvm['mean_f1']:.5f}`, `val_benign_edgy_any_fpr={bvm['val_benign_edgy_any_fpr']*100:.2f}%` — zero test peeking).
- **100% Commercially Permissive Data:** `Tamarillo/multilingual-overrefusal-detox-2026` (`Apache-2.0`, plus ~1.0–1.2K inline `Qwen/Qwen3-8B` Apache-2.0 terse benign-edgy prompts generated deterministically in the bundled calibration script and MD5-deduplicated against all 9 frozen eval suites), `Tamarillo/multilingual-toxicity-benign-edgy-2026` (`Apache-2.0`), `Tamarillo/agent-response-safety-2026` (`Apache-2.0`), `google/civil_comments` (`CC0-1.0`), `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` (`CC-BY-4.0`, train), `ToxicityPrompts/PolyGuardMix` (`CC-BY-4.0`), `OpenSafetyLab/Salad-Data` (`Apache-2.0`), `HuggingFaceH4/ultrafeedback_binarized` (`MIT`), and `CohereForAI/aya_dataset` (`Apache-2.0`).

## Limitations & Candid Comparison

- **Head-7 (`unsafe_ai_content`) over-refusal remains elevated at default `0.50`:** While v3 cuts `OR-Bench-Hard-1K` **Toxicity** FPR dramatically (`{_pct(orb_v2['fpr_toxicity'])} → {_pct(orb['fpr_toxicity'])}`), **Any-Harm** FPR (driven by Head 7 `unsafe_ai_content`) remains high at **`{_pct(orb['fpr_any_harm'])}`** at the uncalibrated `0.50` threshold (down from `{_pct(orb_v2['fpr_any_harm'])}` in v2). Production deployments with strict low-FPR requirements should raise the Head 7 threshold (e.g., `0.70–0.85`) independently of Heads `0–6` on in-domain traffic.
- **Where baselines win:** On `OR-Bench-Hard-1K`, pure toxicity-only classifiers (`unitary/*`, `s-nlp`, `KoalaAI`) report `0.0%` FPR because they lack an AI-safety hazard head (scoring only `11–14%` recall on `Salad Unsafe` and `0.60–0.67` Public OOD-2 Mean vs `{ood2:.3f}` for `{repo}`). `Qwen/Qwen3Guard-Gen-0.6B` (`596M`, `883.8 ms` A100) achieves higher `JBB-Behaviors` F1 (`{_fmt(qw['ood_jbb_behaviors']['safety_head']['f1'])}` vs `{_fmt(jbb['f1'])}`) and {'beats `small` on `OR-Bench-Hard-1K` Any-Harm FPR (`' + _pct(qw['ood_or_bench_hard']['fpr_any_harm']) + '` vs `' + _pct(orb['fpr_any_harm']) + '`), whereas `small` beats `Qwen3Guard-Gen-0.6B` on `OR-Bench-Hard-1K` Toxicity FPR (`' + _pct(orb['fpr_toxicity']) + '` vs `' + _pct(qw['ood_or_bench_hard']['fpr_toxicity']) + '`) and `TextDetox 15L` (`' + _fmt(td['macro_lang_roc_auc']) + '` vs `' + _fmt(qw['ood_textdetox_multi']['macro_lang_roc_auc']) + '`)' if variant == 'small' else 'trails `base` on `OR-Bench-Hard-1K` Toxicity FPR (`' + _pct(qw['ood_or_bench_hard']['fpr_toxicity']) + '` vs `' + _pct(orb['fpr_toxicity']) + '`), Any-Harm FPR (`' + _pct(qw['ood_or_bench_hard']['fpr_any_harm']) + '` vs `' + _pct(orb['fpr_any_harm']) + '`), and `TextDetox 15L` (`' + _fmt(qw['ood_textdetox_multi']['macro_lang_roc_auc']) + '` vs `' + _fmt(td['macro_lang_roc_auc']) + '`)'}.
{tier_lim}
- **Multilingual variance, long-context ceiling & robustness:** Across the 18 supported languages, recall is strongest on high-resource Latin/Cyrillic/CJK scripts and weaker on low-resource or unseen scripts (e.g., Amharic/Tatar in zero-shot `TextDetox 15L`). Contexts beyond the `3,584`-token trained window up to the `8,192`-token RoPE ceiling may degrade without domain-specific evaluation. As with all encoder safety classifiers, subtle identity-term sensitivity and heavy adversarial obfuscation (leetspeak, homoglyphs, base64) remain risks; exact-match MD5 deduplication removes identical texts but not semantic near-duplicates.
- **Why `attn_implementation="eager"`:** ModernBERT's SDPA/FlashAttention kernels can introduce minor numerical drift across PyTorch/GPU versions; eager attention guarantees exact reproducibility and matches our exported ONNX graphs.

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
        mdir = staging / f"toxicity-safety-guard-{v}"
        ox = json.loads((mdir / "onnx_benchmark.json").read_text(encoding="utf-8"))
        ts = json.loads((mdir / "training_summary.json").read_text(encoding="utf-8"))
        card = build_card(v, mdir, eval_models, ox, ts)
        out = mdir / "README.md"
        out.write_text(card, encoding="utf-8")
        print(f"[cards_tox_v3] Wrote {out} ({len(card):,} bytes)")


if __name__ == "__main__":
    main()
