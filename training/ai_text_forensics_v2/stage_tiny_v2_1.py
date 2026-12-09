"""Stage Tamarillo/ai-text-forensics-guard-tiny-en v2.1 (1,024-d Penultimate Feature-KD)
for Stage-2 Pre-Release Audit.

Merges exact head-to-head metrics from /outputs/ccfdf2860e9d/eval_v2_1_vs_v2.json
with /outputs/bebc212d097b/unified_eval_v2.json (verified exact match on live tiny-en v2),
generates updated 2-panel assets/pareto.svg, and copies weights + 3/3 parity-verified ONNX files.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

EVAL_V2_ORIG = Path("/outputs/bebc212d097b/unified_eval_v2.json")
EVAL_V2_1_NEW = Path("/outputs/ccfdf2860e9d/eval_v2_1_vs_v2.json")
SRC_TINY_V2_1 = Path("/outputs/f717a3b4dc1f/model")
ONNX_SMALL = Path("/outputs/1cda194ee264/model/onnx_benchmark.json")
ONNX_BASE = Path("/outputs/bc966a51e554/model/onnx_benchmark.json")
STAGE_DIR = Path("/workspace/release_staging/ai-text-forensics-guard-tiny-en")

OOD6_KEYS = (
    "ood_humanizer_2026",
    "ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all",
    "ood_raid_unseen_models",
    "ood_raid_unseen_domains",
    "ood_raid_unseen_attacks",
    "ood_dmitva",
)


def _ood6(m: dict[str, Any], metric: str = "roc_auc") -> float:
    su = m["suites"]
    return sum(float(su[k][metric]) for k in OOD6_KEYS) / len(OOD6_KEYS)


def build_pareto_svg(models: dict[str, Any]) -> str:
    # (key, label, color, is_hi, dxA, dyA, dxB, dyB)
    cfg = [
        ("tamarillo-tiny-en-v2.1", "Tamarillo tiny-en v2.1 (32M)", "#dc2626", True, 10, -8, 10, -9),
        ("tamarillo-small-en-v2", "Tamarillo small-en v2 (150M)", "#f97316", True, 10, 14, 10, 14),
        ("tamarillo-base-en-v2", "Tamarillo base-en v2 (396M)", "#eab308", True, -172, -10, 10, -10),
        ("tamarillo-tiny-en-v2", "tiny-en v2 (prev)", "#f87171", False, 10, 14, 10, 13),
        ("tamarillo-tiny-en-v1", "tiny-en v1", "#fca5a5", False, 10, 4, 10, 4),
        ("desklib-v1.01", "Desklib v1.01* (434M)", "#a855f7", False, -142, 4, -142, -10),
        ("fakespot-roberta", "Fakespot† (125M)", "#38bdf8", False, 10, -8, 10, -8),
        ("radar-vicuna-7b", "RADAR-Vicuna (355M)", "#64748b", False, -145, 4, 10, 4),
        ("openai-roberta-large", "OpenAI RoBERTa-L (355M)", "#94a3b8", False, -162, -10, 10, -6),
    ]

    W, H = 1040, 480
    mt, ph, pw = 86.0, 316.0, 424.0
    x_left, x_right = 70.0, 578.0
    min_xa, max_xa = math.log10(22.0), math.log10(600.0)
    min_ya, max_ya = 0.42, 0.99
    min_xb, max_xb = 0.0, 54.0
    min_yb, max_yb = 0.62, 1.005

    def sxa(pm: float) -> float:
        return x_left + (math.log10(max(22.0, min(600.0, pm))) - min_xa) / (max_xa - min_xa) * pw

    def sya(v: float) -> float:
        return mt + (1.0 - (max(min_ya, min(max_ya, v)) - min_ya) / (max_ya - min_ya)) * ph

    def sxb(fpr: float) -> float:
        return x_right + (max(min_xb, min(max_xb, fpr)) - min_xb) / (max_xb - min_xb) * pw

    def syb(v: float) -> float:
        return mt + (1.0 - (max(min_yb, min(max_yb, v)) - min_yb) / (max_yb - min_yb)) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: Inter, -apple-system, Segoe UI, sans-serif; background:#ffffff;">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="520" y="30" text-anchor="middle" font-size="17.5" font-weight="700" fill="#0f172a">Tamarillo/ai-text-forensics-guard (v2.1) — Strictly-OOD Pareto Frontier</text>',
        '<text x="520" y="49" text-anchor="middle" font-size="11.5" fill="#475569">1,024-d Feature-KD lifts 32M tiny-en v2.1 to 0.968 OOD-6 AUC &amp; 4.8% ESL IELTS FPR (10.3x lower than Desklib 49.5%)</text>',
    ]

    # Panel A frame + grid
    parts.append(f'<rect x="{x_left}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">(A) Humanized AI vs. ESL Human F1 vs. Size</text>')
    for yt in (0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
        yy = sya(yt)
        parts.append(f'<line x1="{x_left}" y1="{yy:.1f}" x2="{x_left + pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x_left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yt:.2f}</text>')
    for xt in (30, 60, 150, 400):
        xx = sxa(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="11" fill="#475569">{xt}M</text>')
    parts.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt + ph + 36}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Parameters (log scale) — Smaller is Better ←</text>')
    parts.append(f'<text x="{x_left - 44}" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 {x_left - 44} {mt + ph / 2:.1f})">Humanized AI vs. IELTS ESL Macro-F1 ↑</text>')

    # Panel B frame + grid
    parts.append(f'<rect x="{x_right}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">(B) Strictly OOD-6 AUC vs. IELTS ESL Human FPR</text>')
    for yt in (0.65, 0.75, 0.85, 0.95, 1.00):
        yy = syb(yt)
        parts.append(f'<line x1="{x_right}" y1="{yy:.1f}" x2="{x_right + pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x_right - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yt:.2f}</text>')
    for xt in (0, 10, 20, 30, 40, 50):
        xx = sxb(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="11" fill="#475569">{xt}%</text>')
    parts.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt + ph + 36}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">IELTS ESL Human FPR @ 0.50 (n=1,200) — Lower ←</text>')
    parts.append(f'<text x="{x_right - 44}" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 {x_right - 44} {mt + ph / 2:.1f})">Strictly OOD-6 Mean ROC-AUC ↑</text>')

    # Frontier curve connecting tiny-en v2.1 -> base-en v2
    f_a = " ".join(
        f"{sxa(float(models[k]['params_m'])):.1f},{sya(float(models[k]['suites']['ood_humanized_ai_vs_esl_ielts']['macro_f1'])):.1f}"
        for k in ("tamarillo-tiny-en-v2.1", "tamarillo-small-en-v2", "tamarillo-base-en-v2")
    )
    parts.append(f'<polyline points="{f_a}" fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5,4"/>')

    for k, lbl, col, is_hi, dxa, dya, dxb, dyb in cfg:
        m = models[k]
        su = m["suites"]
        pm = float(m["params_m"])
        hf1 = float(su["ood_humanized_ai_vs_esl_ielts"]["macro_f1"])
        o6 = _ood6(m, "roc_auc")
        fpr = float(su["ood_esl_human"]["fpr_at_050"]) * 100.0
        r = 7.5 if k == "tamarillo-tiny-en-v2.1" else (6.5 if is_hi else 4.8)
        sw = 2.0 if is_hi else 1.0
        fw = "700" if is_hi else "500"
        tcol = "#991b1b" if k == "tamarillo-tiny-en-v2.1" else ("#1e293b" if is_hi else "#475569")

        cxa, cya = sxa(pm), sya(hf1)
        parts.append(f'<circle cx="{cxa:.1f}" cy="{cya:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="{sw}"/>')
        parts.append(f'<text x="{cxa + dxa:.1f}" y="{cya + dya:.1f}" font-size="10.5" font-weight="{fw}" fill="{tcol}">{lbl}</text>')

        cxb, cyb = sxb(fpr), syb(o6)
        parts.append(f'<circle cx="{cxb:.1f}" cy="{cyb:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="{sw}"/>')
        parts.append(f'<text x="{cxb + dxb:.1f}" y="{cyb + dyb:.1f}" font-size="10.5" font-weight="{fw}" fill="{tcol}">{lbl}</text>')

    parts.append('<text x="520" y="466" text-anchor="middle" font-size="10.5" fill="#64748b">Apache-2.0 · Tamarillo Open-Model Lab · *Desklib RAID-ID overlap · †Fakespot dmitva overlap · All scores raw uncalibrated softmax (T=1.0)</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_readme(models: dict[str, Any], onnx_tiny: dict[str, Any], onnx_small: dict[str, Any], onnx_base: dict[str, Any], cal: dict[str, Any]) -> str:
    m21 = models["tamarillo-tiny-en-v2.1"]
    m20 = models["tamarillo-tiny-en-v2"]
    ms = models["tamarillo-small-en-v2"]
    mb = models["tamarillo-base-en-v2"]
    su = m21["suites"]
    hvsesl = su["ood_humanized_ai_vs_esl_ielts"]
    esl = su["ood_esl_human"]
    dsr1 = su["ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all"]
    o6_21 = _ood6(m21, "roc_auc")
    o6_21_tpr = _ood6(m21, "tpr_at_5fpr")
    o6_20 = _ood6(m20, "roc_auc")

    fp32 = onnx_tiny["artifacts"]["fp32"]
    fp16 = onnx_tiny["artifacts"]["fp16"]
    q8 = onnx_tiny["artifacts"]["int8"]

    order = [
        ("tamarillo-tiny-en-v2.1", "**Tamarillo tiny-en v2.1 (this model)**", "32.0M", "2,048 (8K)"),
        ("tamarillo-small-en-v2", "`Tamarillo/ai-text-forensics-guard-small-en` (v2)", "149.6M", "2,048 (8K)"),
        ("tamarillo-base-en-v2", "`Tamarillo/ai-text-forensics-guard-base-en` (v2)", "395.8M", "2,048 (8K)"),
        ("tamarillo-tiny-en-v2", "Tamarillo tiny-en v2 *(prev, logit-only KD)*", "32.0M", "2,048 (8K)"),
        ("tamarillo-tiny-en-v1", "Tamarillo tiny-en v1 *(prev)*", "32.0M", "2,048 (8K)"),
        ("desklib-v1.01", "`desklib/ai-text-detector-v1.01`\\* (MIT)", "434.0M", "768 (DeBERTa)"),
        ("fakespot-roberta", "`fakespot-ai/roberta-base-ai-text-detection-v1`†", "124.7M", "512"),
        ("radar-vicuna-7b", "`TrustSafeAI/RADAR-Vicuna-7B`", "355.4M", "512"),
        ("openai-roberta-large", "`openai-community/roberta-large-openai-detector`", "355.4M", "512"),
    ]

    rows_ood6 = []
    rows_esl = []
    for k, label, pm, ctx in order:
        mm = models[k]
        s = mm["suites"]
        o6a = _ood6(mm, "roc_auc")
        o6t = _ood6(mm, "tpr_at_5fpr")
        bold = "**" if k == "tamarillo-tiny-en-v2.1" else ""
        rows_ood6.append(
            f"| {label} | {pm} | {ctx} | "
            f"{bold}{s['ood_humanizer_2026']['roc_auc']:.3f} / {s['ood_humanizer_2026']['tpr_at_5fpr']:.2f}{bold} | "
            f"{bold}{s['ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all']['roc_auc']:.3f} / {s['ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all']['tpr_at_5fpr']:.2f}{bold} | "
            f"{bold}{s['ood_raid_unseen_models']['roc_auc']:.3f} / {s['ood_raid_unseen_models']['tpr_at_5fpr']:.2f}{bold} | "
            f"{bold}{s['ood_raid_unseen_domains']['roc_auc']:.3f} / {s['ood_raid_unseen_domains']['tpr_at_5fpr']:.2f}{bold} | "
            f"{bold}{s['ood_raid_unseen_attacks']['roc_auc']:.3f} / {s['ood_raid_unseen_attacks']['tpr_at_5fpr']:.2f}{bold} | "
            f"{bold}{s['ood_dmitva']['roc_auc']:.3f} / {s['ood_dmitva']['tpr_at_5fpr']:.2f}{bold} | "
            f"{bold}{o6a:.4f} / {o6t:.3f}{bold} |"
        )
        rows_esl.append(
            f"| {label} | {bold}{s['ood_esl_human']['fpr_at_050']*100:.1f}%{bold} | "
            f"{s['ood_esl_human']['mean_p_ai']:.3f} | "
            f"{bold}{s['ood_humanized_ai_vs_esl_ielts']['roc_auc']:.3f} / {s['ood_humanized_ai_vs_esl_ielts']['tpr_at_5fpr']:.2f} / {s['ood_humanized_ai_vs_esl_ielts']['macro_f1']:.3f}{bold} | "
            f"{s['ood_long_context_tail_stress']['roc_auc']:.3f} / {s['ood_long_context_tail_stress']['tpr_at_5fpr']:.2f} | "
            f"{s['ood_raid_long_docs']['roc_auc']:.3f} |"
        )

    return f"""---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-classification
base_model:
- jhu-clsp/ettin-encoder-32m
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
- name: Tamarillo/ai-text-forensics-guard-tiny-en
  results:
  - task:
      type: text-classification
      name: Strictly OOD 6-Suite AI-Text Forensics Composite (Unweighted Macro Avg)
    dataset:
      name: 6-Suite Strictly OOD AI-Text Forensics Benchmark
      type: custom
    metrics:
    - name: OOD-6 Mean ROC-AUC
      type: roc_auc
      value: {round(o6_21, 4)}
    - name: OOD-6 Mean TPR@5%FPR
      type: tpr_at_5fpr
      value: {round(o6_21_tpr, 4)}
  - task:
      type: text-classification
      name: 2nd-Pass Adversarial Humanized AI vs. Non-Native ESL Human Essays (OOD)
    dataset:
      name: Phi-4-mini Humanized AI vs. IELTS ESL Human Essays (OOD, n=1,500)
      type: custom
    metrics:
    - name: ROC-AUC
      type: roc_auc
      value: {round(hvsesl['roc_auc'], 4)}
    - name: TPR@5%FPR
      type: tpr_at_5fpr
      value: {round(hvsesl['tpr_at_5fpr'], 4)}
    - name: Macro-F1
      type: f1
      value: {round(hvsesl['macro_f1'], 4)}
  - task:
      type: text-classification
      name: Non-Native English (ESL) Human False-Positive Audit (OOD)
    dataset:
      name: chillies/ielts-writing-task2-essays (100% Human ESL Essays, OOD, n=1,200)
      type: custom
    metrics:
    - name: False Positive Rate @ 0.50 (raw logits)
      type: fpr
      value: {round(esl['fpr_at_050'], 4)}
  - task:
      type: text-classification
      name: Strictly Unseen 2025-2026 Open-Weight LLM Forensics (OOD)
    dataset:
      name: DeepSeek-R1-Distill-Llama-8B Clean & Adversarial (OOD, n=1,554)
      type: custom
    metrics:
    - name: ROC-AUC
      type: roc_auc
      value: {round(dsr1['roc_auc'], 4)}
    - name: TPR@5%FPR
      type: tpr_at_5fpr
      value: {round(dsr1['tpr_at_5fpr'], 4)}
---

# Tamarillo/ai-text-forensics-guard-tiny-en (v2.1)

**v2.1 Ultra-Fast Edge & Browser Tier (`32.0M`, `9.1 ms` CPU FP32 / `8.6 ms` INT8 / `61.3 MB` FP16 Browser WASM)** — Apache-2.0, zero-`trust_remote_code`, long-context (`2,048` trained / `8,192` native RoPE) English AI-text provenance and adversarial-humanizer detector built on standard `ModernBertForSequenceClassification` (`0 = human`, `1 = ai_generated`).

**What's new in v2.1 (1,024-d Penultimate Feature-KD from `base-en` `396M`):**
- **Massive Cross-Domain Leap (`+2.08pp` OOD-6 AUC, `+6.38pp` OOD-6 TPR@5%FPR):** Replacing v2's scalar-logit-only distillation with **1,024-d Penultimate Feature-KD + Soft-Logit KD + Balanced Low-FPR BCE (`fp_weight=1.40`) + Paired Humanizer KL** lifts **Strictly OOD-6 Mean ROC-AUC from `0.9468` (v2) to `0.9676` (v2.1)** — surpassing `4.7×` larger [`small-en` v2](https://huggingface.co/Tamarillo/ai-text-forensics-guard-small-en) (`0.966`) and approaching `12.4×` larger [`base-en` v2](https://huggingface.co/Tamarillo/ai-text-forensics-guard-base-en) (`0.971`).
- **Cures `RAID Unseen Domains` (`recipes` + `poetry`) Regression:** Jumps from **`0.742 / 0.05` (v2) -> `0.868 / 0.41` (v2.1)** (`+12.59pp` AUC, `8.3×` TPR@5%FPR — exceeding its own `396M` teacher's `0.863 / 0.19`!).
- **Further Slashes Non-Native (ESL) Human False Positives (zero IELTS training leakage):** Cuts IELTS ESL human FPR@0.50 (`n = 1,200`, raw logits `T = 1.0`) from **`19.8%` (v1) -> `7.0%` (v2) -> `4.8%` (v2.1)** — **`10.3×` lower than `desklib/ai-text-detector-v1.01` (`49.5%`)** and **`5.2×` lower than `fakespot` (`24.8%`)** while lifting Humanized AI vs. IELTS ESL Macro-F1 from `0.914` -> **`0.937`** (`0.992` AUC, `98.3%` TPR@5%FPR).
- **Try it locally in your browser:** [Tamarillo AI Text Forensics Demo Space](https://huggingface.co/spaces/Tamarillo/ai-text-forensics-guard-demo) (`61.3 MB` FP16 ONNX via `Transformers.js`).

## Quickstart (`transformers`, <30 Seconds)

Requires **`transformers>=4.48.0`** (for ModernBERT / `ettin-encoder-32m` support):

```bash
pip install -U "transformers>=4.48.0" torch
```

```python
from transformers import pipeline

clf = pipeline(
    "text-classification",
    model="Tamarillo/ai-text-forensics-guard-tiny-en",
    truncation=True,
    max_length=2048,
)
print(clf("Paste an essay, email, or LLM-generated document here..."))
# [{{'label': 'human', 'score': 0.98...}}]
```

![Tamarillo/ai-text-forensics-guard v2.1 Strictly-OOD Pareto Frontier](assets/pareto.svg)

## Strictly OOD 6-Suite Benchmark (Raw Uncalibrated Softmax, `T = 1.0`)

> **Aggregation & Provenance Disclosure:** `OOD-6 Mean` is an unweighted macro-average across 6 strictly out-of-distribution suites (`Humanizer-2026` [`Phi-4-mini` unseen generator + pre-2022 human prose, `n=1,200`], `DeepSeek-R1-Distill-Llama-8B` [strictly unseen family, `n=1,554`], `RAID Unseen Models` [`n=970`], `RAID Unseen Domains` [`recipes` + `poetry`, `n=1,200`], `RAID Unseen Attacks` [`n=796`], and external `dmitva` [`n=1,600`]). Same-family `Qwen3-4B` and in-distribution `MAGE` test rows are strictly excluded from OOD-6. All table scores use raw uncalibrated softmax probabilities (`T = 1.0`).

| Model | Params | Context | `Humanizer-2026` (`AUC / TPR@5%`) | `DeepSeek-R1-8B` (`AUC / TPR@5%`) | `RAID Unseen Models` (`AUC / TPR@5%`) | `RAID Unseen Domains` (`AUC / TPR@5%`) | `RAID Unseen Attacks` (`AUC / TPR@5%`) | `dmitva` (`AUC / TPR@5%`) | **OOD-6 Mean (`AUC / TPR@5%`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows_ood6)}

*\\*`desklib/ai-text-detector-v1.01` was trained on `liamdugan/raid` (so RAID suites are in-distribution for Desklib) and requires custom non-standard `DesklibAIDetectionModel` code.*
*†`fakespot-ai/roberta-base-ai-text-detection-v1` has documented training overlap with `dmitva`.*

## Non-Native (ESL) Human Fairness & Long-Context Stress Tests (OOD)

| Model | ESL IELTS FPR@0.50 ↓ (`n=1,200`) | ESL Mean `P(AI)` ↓ | Humanized AI vs. IELTS ESL (`AUC / TPR@5% / F1`, `n=1,500`) | Long-Context Tail Stress (`AUC / TPR@5%`, `n=400`) | `RAID Long Docs` (`AUC`) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows_esl)}

## Parity-Verified ONNX Exports & 4-Thread CPU Latency

Measured on `Intel(R) Xeon(R) CPU @ 2.20GHz` (AVX2 / FMA / AVX-512F / AVX-512 VNNI, `onnxruntime` `CPUExecutionProvider`, `intra_op_num_threads=4`, batch size `1`):

| Artifact | File | Size | Parity (`n=16` short / `n=8` 2,048-tok) | Max `|Δp|` (short / 2,048-tok) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 2,048 tok |
|---|---|---:|---:|---:|---:|---:|---:|
| **FP32** | `onnx/model.onnx` | {fp32['size_mb']} MB | 100.0% / 100.0% | {fp32['parity_short']['max_abs_prob_diff']:.5f} / {fp32['parity_2048']['max_abs_prob_diff']:.5f} | {fp32['cpu_latency_64']['p50_ms']} ms | {fp32['cpu_latency_512']['p50_ms']} ms | {fp32['cpu_latency_2048']['p50_ms']} ms |
| **FP16 (Browser WASM)** | `onnx/model_fp16.onnx` | **{fp16['size_mb']} MB** | 100.0% / 100.0% | {fp16['parity_short']['max_abs_prob_diff']:.5f} / {fp16['parity_2048']['max_abs_prob_diff']:.5f} | {fp16['cpu_latency_64']['p50_ms']} ms | {fp16['cpu_latency_512']['p50_ms']} ms | {fp16['cpu_latency_2048']['p50_ms']} ms |
| **Gather-INT8** | `onnx/model_quantized.onnx` | {q8['size_mb']} MB | 100.0% / 100.0% | {q8['parity_short']['max_abs_prob_diff']:.5f} / {q8['parity_2048']['max_abs_prob_diff']:.5f} | **{q8['cpu_latency_64']['p50_ms']} ms** | {q8['cpu_latency_512']['p50_ms']} ms | {q8['cpu_latency_2048']['p50_ms']} ms |

### Quickstart (`onnxruntime` CPU & Calibration)

```bash
pip install -U onnxruntime huggingface_hub "transformers>=4.48.0" numpy
```

```python
import json, numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

repo = "Tamarillo/ai-text-forensics-guard-tiny-en"
tok = AutoTokenizer.from_pretrained(repo)
sess = ort.InferenceSession(hf_hub_download(repo, "onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
with open(hf_hub_download(repo, "calibration.json"), encoding="utf-8") as fh:
    cal = json.load(fh)  # temperature={cal['temperature']}, calibrated_thr_5fpr={cal['calibrated_thr_5fpr']}

enc = tok("Sample text to inspect for AI generation.", truncation=True, max_length=2048, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0][0]
scaled = logits / cal["temperature"]
p_ai = float(np.exp(scaled[1] - scaled.max()) / np.exp(scaled - scaled.max()).sum())
print({{"label": "ai_generated" if p_ai >= 0.5 else "human", "p_ai": round(p_ai, 4)}})
```

## Candid Limitations & Where We Lose

- **Long-Context Tail Stress trade-off vs. v2:** On the synthetic `ood_long_context_tail_stress` suite (AI prose appended after 3 long human paragraphs), v2.1 AUC is `0.858` (`0.530` TPR@5%FPR) vs. `0.879` (`0.595`) for v2 (while Macro-F1 improved from `0.445` -> `0.467`). Both vastly outperform 512/768-tok baselines (`desklib` `0.552`, `fakespot` `0.500`).
- **Remaining gap vs. larger models on `dmitva` and `RAID Unseen Domains`:** On `dmitva`, `396M` `base-en` (`0.987 / 0.94`) and `150M` `small-en` (`0.974 / 0.86`) remain stronger than `32M` `tiny-en` v2.1 (`0.962 / 0.84`). On `RAID Unseen Domains` (`recipes` + `poetry`), raw FPR@0.50 is still elevated (`38.3%`, down from `49.5%` in v2); calibrate thresholds on domain-specific human text before gating creative/recipe genres.
- **English-only & short-text limits:** Trained on English text; short snippets (<40 words), heavily edited human+AI co-writing, and code/non-English text have higher variance.
- **Not a sole evidentiary standard:** Never use any statistical AI-text classifier alone for punitive academic or employment decisions without corroborating evidence.

## Training & Data Provenance

- **Backbone:** [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (`32.0M`, `8,192`-token native RoPE).
- **v2.1 Distillation Recipe:** 1,024-d Penultimate Feature-KD (`384 -> 1024 -> 1024` GELU MLP projector, discarded at inference) + Soft-Logit KD + Z-Score Margin MSE + Balanced Low-FPR BCE (`fp_weight=1.40`) + Paired Clean-vs-Humanized KL (`lam_kl=0.30`) from live [`Tamarillo/ai-text-forensics-guard-base-en`](https://huggingface.co/Tamarillo/ai-text-forensics-guard-base-en) (`395.8M`).
- **Commercially clean training mix (`60,671` train / `2,316` val):** `liamdugan/raid` train split (unseen models/domains/attacks strictly held out), `yaful/MAGE` train split, pre-2022 student essays (`ChristophSchuhmann/essays-with-instructions`, Apache-2.0, zero IELTS leakage), and [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026) (`Qwen/Qwen3-8B` clean + 2nd-pass humanized pairs, Apache-2.0).
- **Reproducible code:** [github.com/duoi-bt/tamarillo-guardrails](https://github.com/duoi-bt/tamarillo-guardrails)

## License

Released under the **Apache-2.0** license by [Tamarillo](https://huggingface.co/Tamarillo).
"""


def main() -> None:
    orig = json.loads(EVAL_V2_ORIG.read_text(encoding="utf-8"))["models"]
    new_ev = json.loads(EVAL_V2_1_NEW.read_text(encoding="utf-8"))["models"]
    models = dict(orig)
    models["tamarillo-tiny-en-v2.1"] = new_ev["tiny-en-v2.1-fkd"]

    onnx_tiny = json.loads((SRC_TINY_V2_1 / "onnx_benchmark.json").read_text(encoding="utf-8"))
    onnx_small = json.loads(ONNX_SMALL.read_text(encoding="utf-8"))
    onnx_base = json.loads(ONNX_BASE.read_text(encoding="utf-8"))
    cal = json.loads((SRC_TINY_V2_1 / "calibration.json").read_text(encoding="utf-8"))

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    (STAGE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "onnx").mkdir(parents=True, exist_ok=True)

    for fn in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "calibration.json",
        "onnx_benchmark.json",
    ):
        shutil.copy2(SRC_TINY_V2_1 / fn, STAGE_DIR / fn)

    for fn in (
        "model.onnx",
        "model_fp16.onnx",
        "model_quantized.onnx",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        shutil.copy2(SRC_TINY_V2_1 / "onnx" / fn, STAGE_DIR / "onnx" / fn)

    svg = build_pareto_svg(models)
    (STAGE_DIR / "assets" / "pareto.svg").write_text(svg, encoding="utf-8")
    readme = build_readme(models, onnx_tiny, onnx_small, onnx_base, cal)
    (STAGE_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"[staged] {STAGE_DIR} ({sum(f.stat().st_size for f in STAGE_DIR.rglob('*') if f.is_file()) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
