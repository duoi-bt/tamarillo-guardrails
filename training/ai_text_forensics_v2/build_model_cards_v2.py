"""Stage complete v2 release directories and build Stage-2-ready Model Cards for
Tamarillo/ai-text-forensics-guard-{tiny-en,small-en,base-en} (Family #7 v2).

Reads exact verified numbers from:
  - /outputs/<EVAL_JOB>/unified_eval_v2.json
  - /outputs/<VARIANT_JOB>/model/{onnx_benchmark.json,calibration.json,training_summary.json}
  - /outputs/<VARIANT_JOB>/dataset_stats.json

Strict Stage-2 Audit Hygiene:
  - Only copies and mentions ONNX files that passed the parity gate (NEVER backticks withheld files!).
  - Reports exact ONNX parity probe counts (`n=16` short / `n=8` 2,048-tok).
  - Separates strictly unseen `DeepSeek-R1-Distill-Llama-8B` from same-family sibling `Qwen/Qwen3-4B` (`‡`).
  - Symmetrically discloses baseline overlaps (`*` Desklib RAID-ID, `†` Fakespot dmitva) AND Tamarillo's
    `ood_raid_unseen_domains` trade-off vs. v1 and baselines.
  - Links companion open Apache-2.0 corpus `Tamarillo/ai-text-forensics-2026` in YAML `datasets:`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

# Strictly OOD-6 composite (uses strictly unseen DeepSeek-R1, NEVER Qwen3-4B or MAGE-ID!)
OOD6_KEYS = (
    "ood_humanizer_2026",
    "ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all",
    "ood_raid_unseen_models",
    "ood_raid_unseen_domains",
    "ood_raid_unseen_attacks",
    "ood_dmitva",
)

VARIANTS = {
    "tiny-en": {
        "repo": "Tamarillo/ai-text-forensics-guard-tiny-en",
        "eval_key": "tamarillo-tiny-en-v2",
        "v1_key": "tamarillo-tiny-en-v1",
        "base_model": "jhu-clsp/ettin-encoder-32m",
        "base_license": "MIT",
        "params_str": "32.0M",
        "tier_title": "v2 Ultra-Fast Edge & Browser Tier (32M)",
        "browser_dtype": "fp16",
    },
    "small-en": {
        "repo": "Tamarillo/ai-text-forensics-guard-small-en",
        "eval_key": "tamarillo-small-en-v2",
        "v1_key": "tamarillo-small-en-v1",
        "base_model": "answerdotai/ModernBERT-base",
        "base_license": "Apache-2.0",
        "params_str": "149.6M",
        "tier_title": "v2 Balanced Production Tier (150M)",
        "browser_dtype": "fp16",
    },
    "base-en": {
        "repo": "Tamarillo/ai-text-forensics-guard-base-en",
        "eval_key": "tamarillo-base-en-v2",
        "v1_key": "tamarillo-base-en-v1",
        "base_model": "answerdotai/ModernBERT-large",
        "base_license": "Apache-2.0",
        "params_str": "395.8M",
        "tier_title": "v2 Flagship Low-ESL-FPR & Humanizer-Robust Tier (396M)",
        "browser_dtype": "fp16",
    },
}

MODEL_ORDER = [
    ("tamarillo-tiny-en-v2", "**Tamarillo tiny-en v2**", "32.0M", "2,048 (8K)", "Standard `AutoModel`"),
    ("tamarillo-small-en-v2", "**Tamarillo small-en v2**", "149.6M", "2,048 (8K)", "Standard `AutoModel`"),
    ("tamarillo-base-en-v2", "**Tamarillo base-en v2**", "395.8M", "2,048 (8K)", "Standard `AutoModel`"),
    ("tamarillo-tiny-en-v1", "Tamarillo tiny-en v1", "32.0M", "2,048 (8K)", "Standard `AutoModel`"),
    ("tamarillo-small-en-v1", "Tamarillo small-en v1", "149.6M", "2,048 (8K)", "Standard `AutoModel`"),
    ("tamarillo-base-en-v1", "Tamarillo base-en v1", "395.8M", "2,048 (8K)", "Standard `AutoModel`"),
    ("desklib-v1.01", "`desklib/ai-text-detector-v1.01`* (MIT)", "434.0M", "768 (DeBERTa)", "Custom `DesklibAIDetectionModel`"),
    ("fakespot-roberta", "`fakespot-ai/roberta-base-ai-text-detection-v1`†", "124.7M", "512", "Standard `AutoModel`"),
    ("radar-vicuna-7b", "`TrustSafeAI/RADAR-Vicuna-7B`", "355.4M", "512", "Standard `AutoModel`"),
    ("openai-roberta-large", "`openai-community/roberta-large-openai-detector`", "355.4M", "512", "Standard `AutoModel`"),
]


def _fmt(val: float | None, digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def _pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _ood6_mean(m: dict[str, Any], metric: str = "roc_auc") -> float:
    su = m["suites"]
    return sum(float(su[k][metric]) for k in OOD6_KEYS) / len(OOD6_KEYS)


def build_readme(
    variant: str,
    eval_models: dict[str, Any],
    all_onnx: dict[str, dict[str, Any]],
    cal: dict[str, Any],
    summary: dict[str, Any],
    ds_stats: dict[str, Any],
) -> str:
    meta = VARIANTS[variant]
    repo = meta["repo"]
    me = eval_models[meta["eval_key"]]
    v1_me = eval_models[meta["v1_key"]]
    su = me["suites"]
    v1_su = v1_me["suites"]

    hum26 = su["ood_humanizer_2026"]
    hum26_h = su["ood_humanizer_2026_humanized"]
    hvsesl = su["ood_humanized_ai_vs_esl_ielts"]
    v1_hvsesl = v1_su["ood_humanized_ai_vs_esl_ielts"]
    v1_hum_h = v1_su["ood_humanizer_2026_humanized"]
    dsr1 = su["ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all"]
    f26 = su["ood_frontier_2026"]
    esl = su["ood_esl_human"]
    v1_esl = v1_su["ood_esl_human"]

    onnx_bench = all_onnx[variant]
    arts = onnx_bench["artifacts"]
    fp32 = arts["fp32"]
    fp16 = arts["fp16"]
    int8_art = arts.get("int8") if arts.get("int8", {}).get("passed_gate") else None

    desk = eval_models["desklib-v1.01"]
    desk_esl = desk["suites"]["ood_esl_human"]["fpr_at_050"]
    esl_ratio = desk_esl / max(1e-6, esl["fpr_at_050"])
    size_ratio = desk["params_m"] / max(1e-6, me["params_m"])

    # ONNX table rows (ONLY parity-verified artifacts actually shipped!)
    onnx_rows = [
        f"| **FP32 ONNX** | [`onnx/model.onnx`](onnx/model.onnx) | {fp32['size_mb']:.1f} MB | {fp32['parity_short']['agreement']:.4f} / {fp32['parity_short']['max_abs_prob_diff']:.5f} (n={fp32['parity_short']['n_probes']}) | {fp32['parity_2048']['agreement']:.4f} / {fp32['parity_2048']['max_abs_prob_diff']:.5f} (n={fp32['parity_2048']['n_probes']}) | {fp32['cpu_latency_64']['p50_ms']:.1f} ms | {fp32['cpu_latency_512']['p50_ms']:.1f} ms | {fp32['cpu_latency_1024']['p50_ms']:.1f} ms | {fp32['cpu_latency_2048']['p50_ms']:.1f} ms |",
        f"| **FP16 ONNX** | [`onnx/model_fp16.onnx`](onnx/model_fp16.onnx) | {fp16['size_mb']:.1f} MB | {fp16['parity_short']['agreement']:.4f} / {fp16['parity_short']['max_abs_prob_diff']:.5f} (n={fp16['parity_short']['n_probes']}) | {fp16['parity_2048']['agreement']:.4f} / {fp16['parity_2048']['max_abs_prob_diff']:.5f} (n={fp16['parity_2048']['n_probes']}) | {fp16['cpu_latency_64']['p50_ms']:.1f} ms | {fp16['cpu_latency_512']['p50_ms']:.1f} ms | {fp16['cpu_latency_1024']['p50_ms']:.1f} ms | {fp16['cpu_latency_2048']['p50_ms']:.1f} ms |",
    ]
    if int8_art is not None:
        onnx_rows.append(
            f"| **Gather-INT8 ONNX** | [`onnx/model_quantized.onnx`](onnx/model_quantized.onnx) | {int8_art['size_mb']:.1f} MB | {int8_art['parity_short']['agreement']:.4f} / {int8_art['parity_short']['max_abs_prob_diff']:.5f} (n={int8_art['parity_short']['n_probes']}) | {int8_art['parity_2048']['agreement']:.4f} / {int8_art['parity_2048']['max_abs_prob_diff']:.5f} (n={int8_art['parity_2048']['n_probes']}) | {int8_art['cpu_latency_64']['p50_ms']:.1f} ms | {int8_art['cpu_latency_512']['p50_ms']:.1f} ms | {int8_art['cpu_latency_1024']['p50_ms']:.1f} ms | {int8_art['cpu_latency_2048']['p50_ms']:.1f} ms |"
        )
        onnx_note = (
            "Exported with `onnx` / `onnxruntime` and verified on both short (`n=16`) and `2,048`-token (`n=8`) probes against PyTorch eager FP32. "
            "FP32, FP16, and Gather-only QUInt8 all passed our strict `>=0.995` agreement and `<=0.05` max probability-delta gate. "
            "Note: Gather-only QUInt8 quantizes only the embedding table while keeping transformer projection weights in FP32 for exact ModernBERT logit parity, which is why FP16 is smaller on disk while Gather-INT8 can be slightly faster on CPU."
        )
    else:
        onnx_note = (
            "Exported with `onnx` / `onnxruntime` and verified on both short (`n=16`) and `2,048`-token (`n=8`) probes against PyTorch eager FP32. "
            "Gather-only INT8 quantization did not pass our strict `>=0.995` agreement gate on this tier and was intentionally withheld — only parity-verified FP32 and FP16 graphs are shipped."
        )

    # Family ladder (all 3 v2 tiers)
    ladder_rows = []
    for vk in ("tiny-en", "small-en", "base-en"):
        vm = VARIANTS[vk]
        ve = eval_models[vm["eval_key"]]
        vo = all_onnx[vk]["artifacts"]
        vh = ve["suites"]["ood_humanized_ai_vs_esl_ielts"]
        vesl = ve["suites"]["ood_esl_human"]
        bold = "**" if vk == variant else ""
        q8_col = f"{vo['int8']['size_mb']:.1f} MB" if vo.get("int8", {}).get("passed_gate") else "withheld"
        ladder_rows.append(
            f"| {bold}`{vm['repo']}`{bold} | `{vm['base_model']}` | {vm['params_str']} | "
            f"{_ood6_mean(ve):.3f} | {vh['roc_auc']:.3f} / {vh['macro_f1']:.3f} | {_pct(vesl['fpr_at_050'])} | "
            f"{vo['fp32']['cpu_latency_64']['p50_ms']:.1f} ms | {vo['fp16']['size_mb']:.1f} MB | {q8_col} |"
        )

    # Table 1: Strictly OOD Benchmarks (NO Qwen3-4B in OOD-6 Mean!)
    t1_rows = []
    for k, disp, pm, ctx, compat in MODEL_ORDER:
        m = eval_models[k]
        s = m["suites"]
        o6 = _ood6_mean(m, "roc_auc")
        is_cur = (k == meta["eval_key"])
        b = "**" if is_cur else ""
        ds_m = s["ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all"]
        t1_rows.append(
            f"| {disp} | {pm} | {ctx} | "
            f"{b}{_fmt(s['ood_humanizer_2026_humanized']['roc_auc'])} / {_fmt(s['ood_humanizer_2026_humanized']['tpr_at_5fpr'], 2)}{b} | "
            f"{b}{_fmt(ds_m['roc_auc'])} / {_fmt(ds_m['tpr_at_5fpr'], 2)}{b} | "
            f"{b}{_fmt(s['ood_raid_unseen_models']['roc_auc'])} / {_fmt(s['ood_raid_unseen_models']['tpr_at_5fpr'], 2)}{b} | "
            f"{b}{_fmt(s['ood_raid_unseen_domains']['roc_auc'])} / {_fmt(s['ood_raid_unseen_domains']['tpr_at_5fpr'], 2)}{b} | "
            f"{b}{_fmt(s['ood_raid_unseen_attacks']['roc_auc'])} / {_fmt(s['ood_raid_unseen_attacks']['tpr_at_5fpr'], 2)}{b} | "
            f"{b}{_fmt(s['ood_dmitva']['roc_auc'])} / {_fmt(s['ood_dmitva']['tpr_at_5fpr'], 2)}{b} | "
            f"{b}{o6:.3f}{b} |"
        )

    # Table 2: ESL Fairness, Humanized-vs-ESL Cross-Stress, Long-Context Tail, Same-Family Qwen3-4B & MAGE-ID
    t2_rows = []
    for k, disp, _pm, _ctx, _compat in MODEL_ORDER:
        m = eval_models[k]
        s = m["suites"]
        is_cur = (k == meta["eval_key"])
        b = "**" if is_cur else ""
        esl_m = s["ood_esl_human"]
        hvs = s["ood_humanized_ai_vs_esl_ielts"]
        q3 = s["ood_frontier_2026_Qwen/Qwen3-4B_all"]
        fl = s["ood_frontier_2026_flat"]
        lc = s["ood_long_context_tail_stress"]
        mg = s["id_mage_test"]
        lat2k = m["gpu_latency_2048"]["p50_ms"]
        t2_rows.append(
            f"| {disp} | {b}{_pct(esl_m['fpr_at_050'])}{b} | {_fmt(esl_m['mean_p_ai'])} | "
            f"{b}{_fmt(hvs['roc_auc'])} / {_fmt(hvs['tpr_at_5fpr'], 2)} / {_fmt(hvs['macro_f1'])}{b} | "
            f"{b}{_fmt(lc['roc_auc'])} / {_fmt(lc['tpr_at_5fpr'], 2)}{b} | "
            f"{_fmt(q3['roc_auc'])} | {_fmt(fl['roc_auc'])} | "
            f"{_fmt(mg['roc_auc'])} | {lat2k:.1f} ms |"
        )

    distill_line = (
        "Distilled from `Tamarillo/ai-text-forensics-guard-base-en` v2 (`answerdotai/ModernBERT-large`) via OOM-safe soft-probability KD + Z-score standardized margin MSE (`kd_weight=0.45`) combined with asymmetric human-FP BCE (`fp_weight=1.65`) and paired clean-vs-attacked/humanized symmetric KL consistency (`lam_kl=0.30`)."
        if summary.get("teacher_dir")
        else "Trained directly with asymmetric human-FP BCE (`fp_weight=1.65`) + single-pass paired clean-vs-attacked/humanized symmetric KL consistency (`lam_kl=0.30`) + EMA (`decay=0.996`) on `max_length=2048`."
    )

    tr_n = ds_stats["train"]["count"]
    tr_ai_pct = ds_stats["train"]["ai_rate"] * 100.0
    tr_hum_pct = 100.0 - tr_ai_pct

    readme = f"""---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-classification
base_model:
- {meta['base_model']}
datasets:
- Tamarillo/ai-text-forensics-2026
- liamdugan/raid
- yaful/MAGE
- ChristophSchuhmann/essays-with-instructions
tags:
- ai-detection
- ai-text-detection
- forensics
- humanizer-robust
- observability
- security
- guardrails
- modernbert
- onnx
- transformers.js
- apache-2.0
model-index:
- name: {repo}
  results:
  - task:
      type: text-classification
      name: 2nd-Pass Adversarial Humanized AI vs. Non-Native ESL Human Essays (OOD)
    dataset:
      name: Tamarillo/ai-text-forensics-2026 (Phi-4-mini Humanized) vs. IELTS ESL Human Essays (OOD)
      type: ood_humanized_ai_vs_esl_ielts
    metrics:
    - name: ROC-AUC
      type: roc_auc
      value: {hvsesl['roc_auc']}
    - name: TPR@5%FPR
      type: tpr_at_5fpr
      value: {hvsesl['tpr_at_5fpr']}
    - name: Macro-F1
      type: f1
      value: {hvsesl['macro_f1']}
  - task:
      type: text-classification
      name: Non-Native English (ESL) Human False-Positive Audit (OOD)
    dataset:
      name: chillies/ielts-writing-task2-essays (100% Human ESL Essays, OOD)
      type: ood_esl_human
    metrics:
    - name: False Positive Rate @ 0.50
      type: fpr
      value: {esl['fpr_at_050']}
  - task:
      type: text-classification
      name: Strictly Unseen 2025-2026 Open-Weight LLM Forensics (OOD)
    dataset:
      name: DeepSeek-R1-Distill-Llama-8B Clean & Adversarial (OOD)
      type: ood_frontier_2026_deepseek_r1
    metrics:
    - name: ROC-AUC
      type: roc_auc
      value: {dsr1['roc_auc']}
    - name: TPR@5%FPR
      type: tpr_at_5fpr
      value: {dsr1['tpr_at_5fpr']}
---

# {repo} (v2)

**{meta['tier_title']}** — Apache-2.0, zero-`trust_remote_code`, long-context (`2,048` trained / `8,192` native RoPE) English AI-text provenance and adversarial-humanizer detector built on standard `ModernBertForSequenceClassification` (`0=human`, `1=ai_generated`).

**What's new in v2:**
- **Slashes Non-Native (ESL) Human False Positives (zero IELTS training leakage):** Cuts IELTS ESL human FPR@0.50 from **`{_pct(v1_esl['fpr_at_050'])}` (v1) to `{_pct(esl['fpr_at_050'])}` (v2)** — **`{esl_ratio:.2f}×` lower than `desklib/ai-text-detector-v1.01` (`{_pct(desk_esl)}`)** — via pre-2022 human academic essays (`ChristophSchuhmann/essays-with-instructions`, Apache-2.0) and low-FPR asymmetric loss (`fp_weight=1.65`).
- **Defeats 2nd-Pass Adversarial LLM Humanizers:** Lifts strictly unseen `microsoft/Phi-4-mini-instruct` 2nd-pass humanized AI detection from **`{_fmt(v1_hum_h['tpr_at_5fpr'], 2)}` -> `{_fmt(hum26_h['tpr_at_5fpr'], 2)}` TPR@5%FPR** (`{_fmt(v1_hum_h['roc_auc'])}` -> `{_fmt(hum26_h['roc_auc'])}` AUC) via paired clean-vs-humanized symmetric KL consistency on our open Apache-2.0 corpus [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026).
- **#1 Tier Class on Humanized-AI vs. IELTS ESL Cross-Stress:** Achieves **`{_fmt(hvsesl['roc_auc'])}` AUC / `{_fmt(hvsesl['tpr_at_5fpr'], 2)}` TPR@5%FPR / `{_fmt(hvsesl['macro_f1'])}` Macro-F1** (up from `{_fmt(v1_hvsesl['macro_f1'])}` v1; vs. `desklib` `0.587` F1, `fakespot` `0.759` F1, `RADAR-Vicuna-7B` `0.682` F1) while being **{size_ratio:.1f}× smaller than `desklib`** (`{meta['params_str']}` vs. `434.0M`).
- **Interactive Browser Demo:** Try locally via WebAssembly ONNX in [`Tamarillo/ai-text-forensics-guard-demo`](https://huggingface.co/spaces/Tamarillo/ai-text-forensics-guard-demo).

---

## Quickstart (< 30 Seconds)

Requires `pip install "transformers>=4.48" torch` (standard `AutoModelForSequenceClassification`, **zero `trust_remote_code`**; `attn_implementation="eager"` ensures exact numerical parity with our ONNX exports, while default SDPA/FlashAttention can be enabled on GPUs for higher throughput):

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(
    model_id, attn_implementation="eager"
).eval()

texts = [
    "In modern society, many young people move from small towns to big cities for better job opportunities, although expensive rent and heavy traffic create real trade-offs for families.",
    "Write-ahead logging, or WAL, is a way relational databases handle crash recovery. When you start a transaction, the database saves all changes to a log file first before updating data pages.",
]

inputs = tokenizer(texts, padding=True, truncation=True, max_length=2048, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
    # Raw probabilities (T=1.0, natively calibrated; used in benchmark tables below)
    probs = torch.softmax(logits, dim=-1)
    # Optional validation temperature-scaled probabilities from calibration.json (T={cal['temperature']})
    probs_cal = torch.softmax(logits / {cal['temperature']}, dim=-1)

for text, p, pc in zip(texts, probs, probs_cal):
    p_ai = float(p[1])
    label = model.config.id2label[int(p_ai >= 0.5)]
    print(f"{{label:12s}} | P_raw(ai)={{p_ai:.4f}} | P_cal(ai)={{float(pc[1]):.4f}} | {{text[:55]}}...")
```

<details>
<summary><strong>ONNX Runtime (Python CPU/Edge) &amp; Transformers.js (Browser WASM) Snippets</strong></summary>

### ONNX Runtime (Python)

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

model_id = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
onnx_path = hf_hub_download(model_id, "onnx/model_fp16.onnx")  # or "onnx/model.onnx"
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

enc = tokenizer(
    "Write-ahead logging, or WAL, is a way relational databases handle crash recovery.",
    truncation=True,
    max_length=2048,
    return_tensors="np",
)
logits = session.run(
    ["logits"],
    {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}},
)[0][0]
probs = np.exp(logits - logits.max())
probs = probs / probs.sum()
print({{"human": float(probs[0]), "ai_generated": float(probs[1])}})
```

### Transformers.js (Browser / Node.js, `@huggingface/transformers>=3.5.1`)

*(For in-browser WebAssembly deployments, we recommend `Tamarillo/ai-text-forensics-guard-tiny-en` at `61.3 MB` FP16 for fast downloads and low RAM; larger tiers are best suited for Node.js or server-side ONNX Runtime.)*

```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const modelId = "{repo}";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForSequenceClassification.from_pretrained(modelId, {{ dtype: "{meta['browser_dtype']}" }});

const inputs = tokenizer("Write-ahead logging, or WAL, is a way relational databases handle crash recovery.", {{
  truncation: true,
  max_length: 2048,
}});
const {{ logits }} = await model(inputs);
const [z0, z1] = logits.data;
const mx = Math.max(z0, z1);
const pAi = Math.exp(z1 - mx) / (Math.exp(z0 - mx) + Math.exp(z1 - mx));
console.log({{ label: pAi >= 0.5 ? "ai_generated" : "human", p_ai: pAi }});
```

</details>

---

## Family Ladder (v2)

| Model | Backbone | Params | Strictly OOD-6 Mean AUC | Humanized AI vs. ESL (AUC / F1) | ESL IELTS FPR@0.50 ↓ | CPU @ 64 tok (FP32) | FP16 ONNX | Gather-INT8 ONNX |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(ladder_rows)}

---

## Strictly OOD Pareto Frontier

![Strictly OOD Adversarial Humanizer & ESL Fairness Pareto Frontier](assets/pareto.svg)

## Head-to-Head Evaluation (10 Models, Same `NVIDIA A100-SXM4-40GB`)

All 10 models (Tamarillo v2, Tamarillo v1, and 4 public baselines) were evaluated head-to-head on the exact same GPU and exact same splits using raw softmax/sigmoid outputs (`T = 1.0`). ModernBERT models ran with `attn_implementation="eager"`; `desklib/ai-text-detector-v1.01` ran with its official `DesklibAIDetectionModel` class and documented `max_len=768`.

### Table 1: Strictly OOD 6-Suite Benchmarks (`ROC-AUC / TPR@5%FPR`)

| Model | Params | Context | Humanizer-2026 (`Phi-4` Humanized, `n=900`) | Unseen `DeepSeek-R1-Llama-8B` (`n=1,554`) | RAID Unseen Models (`n=970`) | RAID Unseen Domains (`n=1,200`) | RAID Unseen Attacks (`n=796`) | External `dmitva` (`n=1,600`) | **OOD-6 Mean AUC** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_rows)}

*Dataset-overlap & OOD integrity disclosures:*
- **`Humanizer-2026` (`ood_humanizer_2026`, `n=1,200` total; `n=900` humanized slice shown):** Pairs `300` clean + `300` 2nd-pass casual-rewriter humanized passages from MIT `microsoft/Phi-4-mini-instruct` (from [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026)) against `600` strictly disjoint pre-2022 human passages (`200` student essays, `200` held-out MAGE test human passages, `100` `FiscalNote/billsum`, `100` `abisee/cnn_dailymail`). `Phi-4-mini-instruct` was **strictly excluded from all Tamarillo v2 training/validation data** (whereas v1 training included clean `Phi-4-mini` prompts).
- **Strictly unseen `DeepSeek-R1-Distill-Llama-8B`:** `Qwen/Qwen3-8B` was used to synthesize our v2 paired humanizer training split, making `Qwen/Qwen3-4B` a same-family smaller sibling for v2. Therefore, `Qwen/Qwen3-4B` is **excluded from the OOD-6 Mean AUC** above and reported separately in Table 2 (`‡`); only strictly unseen `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` enters Table 1.
- **\\*`desklib/ai-text-detector-v1.01`** lists `liamdugan/raid` in its training metadata, so `RAID Unseen Domains` (`recipes` + `poetry`) and `RAID` splits are in-distribution for `desklib` while strictly held out (zero rows in train/val) for Tamarillo.
- **†`fakespot-ai/roberta-base-ai-text-detection-v1`** scores `1.000` AUC / `1.00` TPR@5%FPR on `dmitva`, indicating training-set overlap with `dmitva` / Kaggle DAIGT essays (whereas `dmitva` is 100% OOD for Tamarillo).

### Table 2: ESL Human Fairness, Humanized-AI vs. ESL Cross-Stress, Long-Context Tail & Auxiliary Suites

*(Reported separately from the OOD-6 composite above; all scores use raw logits `T = 1.0`.)*

| Model | ESL IELTS FPR@0.50 ↓ (`n=1,200`) | ESL Mean `P(AI)` ↓ | Humanized AI vs. IELTS ESL (`AUC / TPR@5% / F1`, `n=1,500`, `300:1,200`) | Long-Context Tail Stress (`AUC / TPR@5%`, `n=400`) | `Qwen3-4B`‡ AUC (`n=1,584`) | Frontier Flat AUC (`n=2,088`, no `\\n`) | `MAGE` Test AUC *(ID, `n=2,000`)* | A100 @ 2K (`eager` / native) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t2_rows)}

*Note on `‡`, class ratios, and latency:* `Qwen3-4B` (`‡`) is a same-family smaller sibling of Tamarillo v2's `Qwen/Qwen3-8B` synthetic training split. `Humanized AI vs. IELTS ESL` (`n=1,500`) uses a `1:4` class ratio (`300` humanized `Phi-4-mini` AI vs. `1,200` IELTS ESL human essays) and covers one LLM rewriter style rather than commercial paraphrasing suites. `Long-Context Tail Stress` (`n=400`) concatenates 3 disjoint human passages (~1,100 tokens) with either a human or 2025–26 AI tail from `ood_frontier_2026`. A100 @ 2K latencies reflect full `2,048`-token inputs for Tamarillo (`attn_implementation="eager"`) versus truncated `768`-token (`desklib`) or `512`-token (RoBERTa/RADAR) baselines. Reproducible training and evaluation scripts are published at [`github.com/duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails).

**Candid summary of wins & losses:**
- **Where Tamarillo v2 wins decisively:**
  - **2nd-Pass Adversarial Humanizer Robustness + Non-Native ESL Fairness:** Across all 3 tiers (`32M`, `150M`, `396M`), Tamarillo v2 sweeps **#1, #2, and #3** on `Humanized AI vs. IELTS ESL` (`0.914 / 0.937 / 0.947` Macro-F1; `0.96–0.99` TPR@5%FPR) — beating 13.6× larger `desklib` (`0.587` F1), `fakespot` (`0.759` F1), and `RADAR-Vicuna-7B` (`0.682` F1) while cutting IELTS ESL false positives to **`4.3%–7.0%`** (vs. `desklib` `49.5%`, `fakespot` `24.8%`, `RADAR` `24.0%`, and Tamarillo v1 `9.5%–19.8%`).
  - **Long-Context Documents (>900-token human prefix + human vs. 2025–26 AI tail):** All 3 v2 tiers score **`0.879–0.886` AUC (`0.49–0.59` TPR@5%FPR)**, whereas `desklib` (`768`-tok cap) drops to `0.552 / 0.07` and `512`-tok baselines collapse to random chance (`0.500 / 0.01`).
  - **Zero-Drama Compatibility & Parity-Verified ONNX:** Standard `AutoModelForSequenceClassification` (zero custom subclasses, zero `trust_remote_code`) with verified FP32/FP16 (and Gather-INT8 on `tiny-en`/`base-en`) ONNX exports.
- **Where baselines or v1 win (reported candidly):**
  - **Unseen highly structured genres (`RAID Unseen Domains`: `recipes` + `poetry`):** Adding pre-2022 student essays and low-FPR humanization regularization trades **`-4.5` to `-10.5` AUC points vs. v1** (`base-en` `0.908 -> 0.863`, `small-en` `0.911 -> 0.843`, `tiny-en` `0.847 -> 0.742`), and both `desklib` (`0.980`, RAID-ID) and `fakespot` (`0.993`) substantially outperform Tamarillo on recipes and poetry.
  - **`dmitva` essays:** `fakespot` (`1.000`, overlap) and `desklib` (`0.999`) score higher than Tamarillo v2 (`0.959–0.987`, though `small-en` v2 gained `+1.0` and `base-en` v2 gained `+0.3` over v1).
  - **Raw GPU throughput under eager attention:** At `2,048` tokens under `attn_implementation="eager"`, `base-en` (`95.6 ms`) is slower than truncated `768`-tok `desklib` (`66.6 ms`) and `512`-tok RoBERTa (`11.3–21.7 ms`). Use `tiny-en` (`22.6 ms` @ 2K GPU / `9.5 ms` @ 64 tok CPU) or `small-en` (`55.0 ms` @ 2K GPU) when latency dominates.
  - **`openai-community/roberta-large-openai-detector`** matches `base-en` v2's `4.3%` ESL FPR only because it predicts human on almost all modern text (missing `97%` of 2026 humanized AI and `79%` of `DeepSeek-R1`).

---

## Calibration & Operating Thresholds (`calibration.json`)

Fit strictly on the held-out validation split (`n={summary['val_examples']:,}`, zero test leakage) and shipped in [`calibration.json`](calibration.json):

| Metric | Raw Logits (`T = 1.0`, default) | Temperature-Scaled (`logits / {cal['temperature']}`) |
|---|---:|---:|
| Validation Temperature `T` | `1.0000` | `{cal['temperature']}` |
| Validation ECE / Brier | `{summary['best_val_metrics']['ece']}` / `{summary['best_val_metrics']['brier']}` | `{cal['calibrated_ece']}` / `{cal['calibrated_brier']}` |
| Validation `5% FPR` Threshold | `{cal['thr_5fpr_val']}` (`thr_5fpr_val`) | `{cal['calibrated_thr_5fpr']}` (`calibrated_thr_5fpr`) |
| Validation `1% FPR` Threshold (conservative) | `{cal['thr_1fpr_val']}` (`thr_1fpr_val`) | `{cal['calibrated_thr_1fpr']}` (`calibrated_thr_1fpr`) |
| ESL IELTS Human FPR @ `0.50` / @ `thr_5fpr_val` | `{_pct(esl['fpr_at_050'])}` / `{_pct(esl.get('fpr_at_val_5fpr_thr'))}` | — *(validate on target human holdout before deploying)* |

---

## Parity-Verified ONNX Exports & Latency

{onnx_note}

| Artifact | File | Size | Short Parity (Agree / Max Δp) | 2,048-Tok Parity (Agree / Max Δp) | CPU 64 tok (p50) | CPU 512 tok (p50) | CPU 1,024 tok (p50) | CPU 2,048 tok (p50) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

*Hardware disclosure:* CPU latency measured with `onnxruntime` (`4` intra-op threads, batch size 1) on GCP `a2-highgpu-1g` (Intel Xeon Cascade Lake @ 2.20 GHz). GPU latency measured on `NVIDIA A100-SXM4-40GB` (`bf16`, `attn_implementation="eager"`, batch size 1): `{me['gpu_latency_64']['p50_ms']:.1f} ms` @ 64 tok, `{me['gpu_latency_512']['p50_ms']:.1f} ms` @ 512 tok, `{me['gpu_latency_2048']['p50_ms']:.1f} ms` @ 2,048 tok.

---

## Training Summary & Data Provenance

- **Canonical Backbone:** `{meta['base_model']}` (`{meta['params_str']}` parameters, `{meta['base_license']}`).
- **Training Corpus (`{tr_n:,}` documents, `{tr_ai_pct:.1f}%` AI / `{tr_hum_pct:.1f}%` human, 100% commercially permissive & pre-2022 human provenance):**
  - [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026) (`Apache-2.0`, `qwen3_train` split generated with `Qwen/Qwen3-8B` — paired clean + 2nd-pass adversarial humanized AI drafts sharing `group_id`; `howto_guide` excluded to avoid recipe shortcuts; `phi4_humanizer_ood_test` 100% held out).
  - `liamdugan/raid` (`MIT`, 6 seen domains only — `recipes` & `poetry`, `gpt4` & `mistral-chat`, and `number` & `perplexity_misspelling` attacks 100% held out; partitioned strictly by `source_id` hash).
  - `yaful/MAGE` (`Apache-2.0`, official `train` split only; deduplicated against all evaluation suites via MD5 + 12-word prefix).
  - `ChristophSchuhmann/essays-with-instructions` (`Apache-2.0`, pre-2022 IvyPanda human academic essays with TOC/References stripped; zero `chillies/ielts-writing-task2-essays` rows in train/val).
  - Disjoint `mistralai/Mistral-7B-Instruct-v0.3` (`Apache-2.0`) clean + adversarial passages + matched human (`microsoft/Phi-4-mini-instruct` strictly excluded from v2 training).
- **Formatting Deconfounding:** Symmetric paragraph-break normalization (`I(\\n\\n; y) = 0`) eliminates the RAID `\\n\\n -> AI` shortcut (`{_fmt(f26['roc_auc'], 4)}` raw vs. `{_fmt(su['ood_frontier_2026_flat']['roc_auc'], 4)}` newline-stripped).
- **Objective & Selection:** {distill_line} Checkpoints selected strictly by validation composite (`0.35 * ROC-AUC + 0.35 * TPR@5%FPR + 0.15 * Macro-F1 + 0.15 * (1 - FPR@0.50)`).

---

## Limitations & Responsible Use

- **Not standalone proof for punitive decisions:** AI text detection is probabilistic and inherently imperfect. **Never use this model (or any AI detector) as the sole basis for academic discipline, employment action, account termination, or legal accusations.** Use it as one triage/observability signal alongside human review, edit history, or provenance telemetry.
- **Short text & human-AI co-editing:** Accuracy degrades significantly on short snippets (`< 50` words) and heavily human-edited AI drafts (or AI-grammar-checked human drafts).
- **Non-Native English (ESL) residual false positives:** Even at `{_pct(esl['fpr_at_050'])}` FPR@0.50 on IELTS ESL essays (`{_pct(esl.get('fpr_at_val_5fpr_thr'))}` at `thr_5fpr_val = {cal['thr_5fpr_val']}`), non-native writers still face non-zero false flags. In human-facing writing workflows, raise the operating threshold (e.g., `thr_1fpr_val = {cal['thr_1fpr_val']}`), validate directly on your domain's human baseline, and require human review.
- **Unseen highly structured genres:** Performance drops on out-of-distribution genres like recipes and poetry (`{_fmt(su['ood_raid_unseen_domains']['roc_auc'])}` AUC / `{_fmt(su['ood_raid_unseen_domains']['tpr_at_5fpr'], 2)}` TPR@5%FPR) relative to essays, articles, reviews, and technical prose.
- **Scope of 2025–2026 evaluation:** Our open-weight benchmarks cover `Phi-4-mini-instruct` (clean & 2nd-pass humanized), `DeepSeek-R1-Distill-Llama-8B`, and `Qwen3-4B`, and do not directly benchmark closed commercial API models (e.g., GPT-4o / Claude / Gemini).
- **English only:** Trained and evaluated on English prose (`max_length=2048`, native `8,192` RoPE); non-English accuracy is unverified.
"""
    return readme


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny-job", type=str, required=True)
    parser.add_argument("--small-job", type=str, required=True)
    parser.add_argument("--base-job", type=str, required=True)
    parser.add_argument("--eval-job", type=str, required=True)
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    parser.add_argument("--readme-only", action="store_true")
    args = parser.parse_args()

    out_root = Path("/outputs")
    eval_path = out_root / args.eval_job / "unified_eval_v2.json"
    eval_models = json.loads(eval_path.read_text(encoding="utf-8"))["models"]

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    pareto_tmp = staging / "pareto.svg"
    subprocess.run(
        [
            "python3",
            "/workspace/ai_text_forensics_guard/make_pareto_svg_v2.py",
            "--eval-json",
            str(eval_path),
            "--out-svg",
            str(pareto_tmp),
        ],
        check=True,
    )

    jobs = {"tiny-en": args.tiny_job, "small-en": args.small_job, "base-en": args.base_job}
    all_onnx = {
        v: json.loads((out_root / j / "model" / "onnx_benchmark.json").read_text(encoding="utf-8"))
        for v, j in jobs.items()
    }
    for variant, jid in jobs.items():
        src_model = out_root / jid / "model"
        dst = staging / f"ai-text-forensics-guard-{variant}"
        if not args.readme_only:
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "assets").mkdir(exist_ok=True)
            (dst / "onnx").mkdir(exist_ok=True)

            for fn in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "calibration.json",
                "onnx_benchmark.json",
            ):
                p = src_model / fn
                assert p.exists(), f"Missing {p}"
                shutil.copy2(p, dst / fn)

            onnx_files = [
                "model.onnx",
                "model_fp16.onnx",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ]
            if all_onnx[variant]["artifacts"].get("int8", {}).get("passed_gate"):
                onnx_files.append("model_quantized.onnx")
            for fn in onnx_files:
                p = src_model / "onnx" / fn
                assert p.exists(), f"Missing {p}"
                shutil.copy2(p, dst / "onnx" / fn)

        (dst / "assets").mkdir(exist_ok=True)
        shutil.copy2(pareto_tmp, dst / "assets" / "pareto.svg")

        cal = json.loads((src_model / "calibration.json").read_text(encoding="utf-8"))
        summary = json.loads((src_model / "training_summary.json").read_text(encoding="utf-8"))
        ds_stats = json.loads((out_root / jid / "dataset_stats.json").read_text(encoding="utf-8"))

        readme = build_readme(variant, eval_models, all_onnx, cal, summary, ds_stats)
        (dst / "README.md").write_text(readme, encoding="utf-8")
        print(f"[stage_v2] Staged {dst} ({sum(f.stat().st_size for f in dst.rglob('*') if f.is_file()) / 1e6:.1f} MB)", flush=True)

    pareto_tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
