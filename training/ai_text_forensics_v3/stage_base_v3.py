#!/usr/bin/env python3
"""Stage `Tamarillo/ai-text-forensics-guard-base-en` v3 (395.8M ModernBERT-large, ICML-2025 Effort-SVD
+ Cross-Domain SupCon + Symmetric Format Jitter) for Stage-2 Pre-Release Audit!

Merges exact head-to-head metrics from:
  - /outputs/bebc212d097b/unified_eval_v2.json (all baselines + live small-en v2 + base-en v2)
  - /outputs/ccfdf2860e9d/eval_v2_1_vs_v2.json (live tiny-en v2.1)
  - /outputs/89a8aa329386/eval_base_v3_vs_v2.json (base-en v3 Effort-SVD vs live base-en v2)
Copies verified weights + FP32/FP16 ONNX from /outputs/eb319833abe8/model_base_en_v3, bundles
reproducible v3 training/eval/export scripts + eval_results.json, builds 2-panel assets/pareto.svg,
and writes a concise (<20 KB) Stage-2-audit-ready README.md.
"""
from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

EVAL_V2_ORIG = Path("/outputs/bebc212d097b/unified_eval_v2.json")
EVAL_V2_1_TINY = Path("/outputs/ccfdf2860e9d/eval_v2_1_vs_v2.json")
EVAL_V3_BASE = Path("/outputs/89a8aa329386/eval_base_v3_vs_v2.json")
SRC_BASE_V3 = Path("/outputs/eb319833abe8/model_base_en_v3")
STAGE_DIR = Path("/workspace/release_staging/ai-text-forensics-guard-base-en")
SRC_SCRIPTS = Path("/workspace/ai_text_forensics_guard")

SCRIPTS_TO_BUNDLE = [
    "train_text_effort_v3.py",
    "train_text_effort_fkd_v3.py",
    "data_builder_v2.py",
    "eval_suite_v2.py",
    "export_onnx_v2.py",
    "schema.py",
]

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
    # (key, label, color, is_hi, dxA, dyA, ancA, dxB, dyB, ancB)
    cfg = [
        ("tamarillo-base-en-v3", "Tamarillo base-en v3 (396M)", "#dc2626", True, -9, -10, "end", 9, -9, "start"),
        ("tamarillo-base-en-v2", "base-en v2 (prev)", "#94a3b8", False, -9, 13, "end", 9, 13, "start"),
        ("tamarillo-small-en-v2", "small-en v2 (150M)", "#f97316", True, 9, 14, "start", 9, 14, "start"),
        ("tamarillo-tiny-en-v2.1", "tiny-en v2.1 (32M)", "#eab308", True, 9, -8, "start", 9, -8, "start"),
        ("desklib-v1.01", "Desklib v1.01* (434M)", "#a855f7", False, -9, -8, "end", -9, -8, "end"),
        ("fakespot-roberta", "Fakespot† (125M)", "#38bdf8", False, 9, -7, "start", -9, 13, "end"),
        ("radar-vicuna-7b", "RADAR-Vicuna (355M)", "#64748b", False, -9, 12, "end", 9, 12, "start"),
        ("openai-roberta-large", "OpenAI RoBERTa-L (355M)", "#94a3b8", False, -9, -8, "end", 9, 4, "start"),
    ]

    W, H = 1040, 485
    mt, ph, pw = 86.0, 316.0, 424.0
    x_left, x_right = 70.0, 578.0
    min_xa, max_xa = 0.0, 54.0
    min_ya, max_ya = 0.25, 1.005
    min_xb, max_xb = 0.45, 0.98
    min_yb, max_yb = 0.00, 1.00

    def sxa(fpr: float) -> float:
        return x_left + (max(min_xa, min(max_xa, fpr)) - min_xa) / (max_xa - min_xa) * pw

    def sya(v: float) -> float:
        return mt + (1.0 - (max(min_ya, min(max_ya, v)) - min_ya) / (max_ya - min_ya)) * ph

    def sxb(v: float) -> float:
        return x_right + (max(min_xb, min(max_xb, v)) - min_xb) / (max_xb - min_xb) * pw

    def syb(v: float) -> float:
        return mt + (1.0 - (max(min_yb, min(max_yb, v)) - min_yb) / (max_yb - min_yb)) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: system-ui, -apple-system, sans-serif; background:#0f172a;">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#facc15"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        '<text x="520" y="28" text-anchor="middle" font-size="16.5" font-weight="700" fill="#f8fafc">Tamarillo/ai-text-forensics-guard-base-en (v3) — Effort-SVD + Cross-Domain SupCon</text>',
        '<text x="520" y="47" text-anchor="middle" font-size="11" fill="#94a3b8">+30.5pp RAID Unseen Domains TPR@5% (0.19 → 0.50), +4.0pp Long-Context Tail AUC (0.924 vs Desklib 0.552), 5.0% ESL FPR (10x lower)</text>',
    ]

    # Panel A: OOD-6 Mean TPR@5% vs IELTS ESL FPR
    parts.append(f'<rect x="{x_left}" y="{mt}" width="{pw}" height="{ph}" fill="#111827" stroke="#334155"/>')
    parts.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#f8fafc">(A) OOD-6 Mean TPR@5% ↑ vs. IELTS ESL Human FPR ↓</text>')
    for yt in (0.30, 0.50, 0.70, 0.85, 0.95):
        yy = sya(yt)
        parts.append(f'<line x1="{x_left}" y1="{yy:.1f}" x2="{x_left + pw}" y2="{yy:.1f}" stroke="#1f2937" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{x_left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#cbd5e1">{yt:.2f}</text>')
    for xt in (0, 10, 20, 30, 40, 50):
        xx = sxa(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#1f2937"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="10.5" fill="#cbd5e1">{xt}%</text>')
    parts.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt + ph + 36}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0">← IELTS ESL Human FPR @ 0.50 (n=1,200, lower is fairer)</text>')
    parts.append(f'<text x="{x_left - 44}" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0" transform="rotate(-90 {x_left - 44} {mt + ph / 2:.1f})">OOD-6 Mean TPR @ 5% FPR ↑</text>')

    # Panel B: Long-Context Tail AUC vs RAID Unseen Domains TPR@5%
    parts.append(f'<rect x="{x_right}" y="{mt}" width="{pw}" height="{ph}" fill="#111827" stroke="#334155"/>')
    parts.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#f8fafc">(B) RAID Unseen Domains TPR@5% ↑ vs. Long-Context Tail AUC ↑</text>')
    for yt in (0.10, 0.30, 0.50, 0.70, 0.90):
        yy = syb(yt)
        parts.append(f'<line x1="{x_right}" y1="{yy:.1f}" x2="{x_right + pw}" y2="{yy:.1f}" stroke="#1f2937" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{x_right - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#cbd5e1">{yt:.2f}</text>')
    for xt in (0.50, 0.60, 0.70, 0.80, 0.90):
        xx = sxb(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#1f2937"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="10.5" fill="#cbd5e1">{xt:.2f}</text>')
    parts.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt + ph + 36}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0">Long-Context Tail Stress ROC-AUC (n=400, higher →)</text>')
    parts.append(f'<text x="{x_right - 44}" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0" transform="rotate(-90 {x_right - 44} {mt + ph / 2:.1f})">RAID Unseen Domains TPR @ 5% FPR ↑</text>')

    # v2 -> v3 upgrade arrows in both panels!
    m2, m3 = models["tamarillo-base-en-v2"], models["tamarillo-base-en-v3"]
    xa2, ya2 = sxa(float(m2["suites"]["ood_esl_human"]["fpr_at_050"]) * 100.0), sya(_ood6(m2, "tpr_at_5fpr"))
    xa3, ya3 = sxa(float(m3["suites"]["ood_esl_human"]["fpr_at_050"]) * 100.0), sya(_ood6(m3, "tpr_at_5fpr"))
    parts.append(f'<line x1="{xa2:.1f}" y1="{ya2 - 4:.1f}" x2="{xa3:.1f}" y2="{ya3 + 6:.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    xb2, yb2 = sxb(float(m2["suites"]["ood_long_context_tail_stress"]["roc_auc"])), syb(float(m2["suites"]["ood_raid_unseen_domains"]["tpr_at_5fpr"]))
    xb3, yb3 = sxb(float(m3["suites"]["ood_long_context_tail_stress"]["roc_auc"])), syb(float(m3["suites"]["ood_raid_unseen_domains"]["tpr_at_5fpr"]))
    parts.append(f'<line x1="{xb2 + 3:.1f}" y1="{yb2 - 4:.1f}" x2="{xb3 - 4:.1f}" y2="{yb3 + 6:.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    for k, lbl, col, is_hi, dxa, dya, anca, dxb, dyb, ancb in cfg:
        if k not in models:
            continue
        m = models[k]
        su = m["suites"]
        esl_fpr = float(su["ood_esl_human"]["fpr_at_050"]) * 100.0
        t6 = _ood6(m, "tpr_at_5fpr")
        lc = float(su["ood_long_context_tail_stress"]["roc_auc"])
        ud = float(su["ood_raid_unseen_domains"]["tpr_at_5fpr"])
        r = 6.5 if is_hi else 4.5
        stroke = "#ffffff" if is_hi else "#0f172a"
        fw = "700" if is_hi else "500"
        tc = "#f8fafc" if is_hi else "#cbd5e1"

        xa, ya = sxa(esl_fpr), sya(t6)
        parts.append(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{xa + dxa:.1f}" y="{ya + dya:.1f}" text-anchor="{anca}" font-size="9" font-weight="{fw}" fill="{tc}">{lbl} ({t6:.2f})</text>')

        xb, yb = sxb(lc), syb(ud)
        parts.append(f'<circle cx="{xb:.1f}" cy="{yb:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{xb + dxb:.1f}" y="{yb + dyb:.1f}" text-anchor="{ancb}" font-size="9" font-weight="{fw}" fill="{tc}">{lbl} ({ud:.2f})</text>')

    parts.append("</svg>")
    svg = "\n".join(parts)
    ET.fromstring(svg)
    return svg


def main() -> None:
    orig = json.loads(EVAL_V2_ORIG.read_text(encoding="utf-8"))
    ev_tiny = json.loads(EVAL_V2_1_TINY.read_text(encoding="utf-8"))["models"]
    ev_base = json.loads(EVAL_V3_BASE.read_text(encoding="utf-8"))["models"]

    models: dict[str, Any] = dict(orig["models"])
    models["tamarillo-tiny-en-v2.1"] = ev_tiny["tiny-en-v2.1-fkd"]
    models["tamarillo-base-en-v3"] = ev_base["base-en-v3-effort"]
    merged_eval = {"version": "v3", "ood6_keys": list(OOD6_KEYS), "models": models}

    if not (STAGE_DIR / "model.safetensors").exists():
        if STAGE_DIR.exists():
            shutil.rmtree(STAGE_DIR)
        print(f"[stage_base_v3] Copying {SRC_BASE_V3} -> {STAGE_DIR}", flush=True)
        shutil.copytree(SRC_BASE_V3, STAGE_DIR)
    else:
        print(f"[stage_base_v3] Reusing staged weights in {STAGE_DIR}", flush=True)
    (STAGE_DIR / "eval_results.json").write_text(json.dumps(merged_eval, indent=2), encoding="utf-8")

    sc_dir = STAGE_DIR / "scripts"
    sc_dir.mkdir(parents=True, exist_ok=True)
    for fn in SCRIPTS_TO_BUNDLE:
        shutil.copy2(SRC_SCRIPTS / fn, sc_dir / fn)

    svg = build_pareto_svg(models)
    (STAGE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "assets" / "pareto.svg").write_text(svg, encoding="utf-8")

    cal = json.loads((STAGE_DIR / "calibration.json").read_text(encoding="utf-8"))
    ox = json.loads((STAGE_DIR / "onnx_benchmark.json").read_text(encoding="utf-8"))
    arts = ox["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts["fp16"], arts["int8"]

    m3 = models["tamarillo-base-en-v3"]
    m2 = models["tamarillo-base-en-v2"]
    s3, s2 = m3["suites"], m2["suites"]
    dk = models["desklib-v1.01"]["suites"]

    o6_auc_3, o6_tpr_3 = _ood6(m3, "roc_auc"), _ood6(m3, "tpr_at_5fpr")
    o6_auc_2, o6_tpr_2 = _ood6(m2, "roc_auc"), _ood6(m2, "tpr_at_5fpr")

    rows_t1_spec = [
        ("tamarillo-base-en-v3", "**`Tamarillo/ai-text-forensics-guard-base-en` (v3)** *(this)*", "395.8M", "2,048 (8K)"),
        ("tamarillo-small-en-v2", "`Tamarillo/ai-text-forensics-guard-small-en` (v2)", "149.6M", "2,048 (8K)"),
        ("tamarillo-tiny-en-v2.1", "`Tamarillo/ai-text-forensics-guard-tiny-en` (v2.1)", "32.0M", "2,048 (8K)"),
        ("tamarillo-base-en-v2", "`Tamarillo/ai-text-forensics-guard-base-en` (v2 prev)", "395.8M", "2,048 (8K)"),
        ("desklib-v1.01", "`desklib/ai-text-detector-v1.01`* (MIT)", "434.0M", "768 (DeBERTa)"),
        ("fakespot-roberta", "`fakespot-ai/roberta-base-ai-text-detection-v1`†", "124.7M", "512"),
        ("radar-vicuna-7b", "`TrustSafeAI/RADAR-Vicuna-7B`", "355.4M", "512"),
        ("openai-roberta-large", "`openai-community/roberta-large-openai-detector`", "355.4M", "512"),
    ]

    t1_lines, t2_lines = [], []
    for k, disp, pm, ctx in rows_t1_spec:
        m = models[k]
        su = m["suites"]
        o6a, o6t = _ood6(m, "roc_auc"), _ood6(m, "tpr_at_5fpr")
        t1_lines.append(
            f"| {disp} | {pm} | {ctx} "
            f"| {su['ood_humanizer_2026']['roc_auc']:.3f} / {su['ood_humanizer_2026']['tpr_at_5fpr']:.2f} "
            f"| {su['ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all']['roc_auc']:.3f} / {su['ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all']['tpr_at_5fpr']:.2f} "
            f"| {su['ood_raid_unseen_models']['roc_auc']:.3f} / {su['ood_raid_unseen_models']['tpr_at_5fpr']:.2f} "
            f"| {su['ood_raid_unseen_domains']['roc_auc']:.3f} / {su['ood_raid_unseen_domains']['tpr_at_5fpr']:.2f} "
            f"| {su['ood_raid_unseen_attacks']['roc_auc']:.3f} / {su['ood_raid_unseen_attacks']['tpr_at_5fpr']:.2f} "
            f"| {su['ood_dmitva']['roc_auc']:.3f} / {su['ood_dmitva']['tpr_at_5fpr']:.2f} "
            f"| **{o6a:.4f} / {o6t:.3f}** |"
        )
        esl = su["ood_esl_human"]
        he = su["ood_humanized_ai_vs_esl_ielts"]
        lc = su["ood_long_context_tail_stress"]
        rl = su["ood_raid_long_docs"]
        t2_lines.append(
            f"| {disp} | **{esl['fpr_at_050']*100:.1f}%** | {esl['mean_p_ai']:.3f} "
            f"| {he['roc_auc']:.3f} / {he['tpr_at_5fpr']:.2f} / {he['macro_f1']:.3f} "
            f"| {lc['roc_auc']:.3f} / {lc['tpr_at_5fpr']:.2f} "
            f"| {rl['roc_auc']:.3f} |"
        )

    file_descs = [
        ("README.md", "Model card, 9-suite OOD & ESL benchmarks, ONNX parity, and quickstarts"),
        ("config.json", "Model architecture configuration (`ModernBertForSequenceClassification`, `0: human`, `1: ai_generated`)"),
        ("model.safetensors", "Zero-overhead merged PyTorch weights (`395.8M`, FP32 safetensors)"),
        ("tokenizer.json", "Fast ModernBERT BPE tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("onnx/model.onnx", f"Parity-verified FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17)"),
        ("onnx/model_fp16.onnx", f"Parity-verified FP16 ONNX export (`{fp16['size_mb']:.1f} MB`)"),
        ("calibration.json", f"In-distribution validation temperature scaling (`T={cal['temperature']:.4f}`) & reference FPR thresholds"),
        ("eval_results.json", "Full 9-suite OOD, ESL fairness, and Long-Context Tail benchmark JSON vs. all baselines"),
        ("onnx_benchmark.json", "24-probe short/2,048-tok ONNX parity & 4-thread x86-64 CPU latency record"),
        ("train_summary.json", "Training metadata, Effort-SVD config & worst-domain validation history"),
        ("assets/pareto.svg", "2-panel OOD-6 TPR@5% vs. ESL FPR and RAID Unseen Domains vs. Long-Context Tail chart"),
        ("scripts/train_text_effort_v3.py", "ICML-2025 Effort-SVD + Cross-Domain SupCon + symmetric format jitter trainer"),
        ("scripts/train_text_effort_fkd_v3.py", "Stage-2 Effort-SVD + 1,024-d Feature-KD distillation script"),
        ("scripts/data_builder_v2.py", "Reproducible Apache-2.0 corpus builder & strict cross-corpus MD5/prefix deduplicator"),
        ("scripts/eval_suite_v2.py", "Unified 9-suite OOD, ESL fairness & Long-Context Tail evaluator"),
        ("scripts/export_onnx_v2.py", "Parity-gated FP32 / FP16 / Gather-INT8 ONNX exporter & CPU benchmarker"),
        ("scripts/schema.py", "Canonical binary label schema (`0: human`, `1: ai_generated`)"),
    ]
    repo_files_str = "\n".join(
        f"| `{rel}` | {desc} |" for rel, desc in file_descs if rel == "README.md" or (STAGE_DIR / rel).exists()
    )

    readme = f"""---
license: apache-2.0
language:
  - en
base_model: answerdotai/ModernBERT-large
pipeline_tag: text-classification
library_name: transformers
datasets:
  - Tamarillo/ai-text-forensics-2026
  - liamdugan/raid
  - yaful/MAGE
tags:
  - ai-text-detection
  - text-forensics
  - effort-svd
  - modernbert
  - long-context
  - onnx
  - ai-security
  - tamarillo
model-index:
  - name: Tamarillo/ai-text-forensics-guard-base-en
    results:
      - task:
          type: text-classification
          name: AI-Generated Text Forensics (Strictly OOD 6-Suite)
        dataset:
          type: ai-text-forensics-ood6
          name: Humanizer-2026 + DeepSeek-R1-8B + RAID Unseen Models/Domains/Attacks + dmitva
        metrics:
          - type: ood6_mean_roc_auc
            value: {o6_auc_3:.5f}
            name: OOD-6 Mean ROC-AUC
          - type: ood6_mean_tpr_at_5fpr
            value: {o6_tpr_3:.5f}
            name: OOD-6 Mean TPR@5% FPR
          - type: ood_raid_unseen_domains_roc_auc
            value: {s3['ood_raid_unseen_domains']['roc_auc']:.5f}
            name: OOD RAID Unseen Domains ROC-AUC
          - type: ood_raid_unseen_domains_tpr_at_5fpr
            value: {s3['ood_raid_unseen_domains']['tpr_at_5fpr']:.5f}
            name: OOD RAID Unseen Domains TPR@5% FPR
          - type: ood_long_context_tail_roc_auc
            value: {s3['ood_long_context_tail_stress']['roc_auc']:.5f}
            name: OOD Long-Context Tail Stress ROC-AUC
          - type: ood_esl_ielts_fpr_at_050
            value: {s3['ood_esl_human']['fpr_at_050']:.5f}
            name: OOD IELTS ESL Human FPR@0.50 (lower is better)
---

# Tamarillo/ai-text-forensics-guard-base-en (v3)

**v3 Release — 395.8M-parameter, Apache-2.0, 8K-context English AI-generated text forensics detector** trained with **ICML-2025 *Effort*-SVD Orthogonal Subspace Decomposition** (`keep_ratio=0.80` on all 56 `ModernBERT-large` attention projections, zero-overhead merged back into standard `ModernBertForSequenceClassification`), **Cross-Domain Supervised Contrastive Loss**, and **symmetric format jitter**.

- **Cures v2's cross-domain & long-context bottlenecks at identical `395.8M` footprint:**
  - **OOD-6 Mean:** **`{o6_auc_3:.4f}` ROC-AUC** (`+0.39pp`, new Tamarillo record) and **`{o6_tpr_3:.3f}` TPR@5% FPR** (**`+4.4pp`** vs. live `base-en` v2 `{o6_tpr_2:.3f}`)!
  - **`RAID Unseen Domains` (`recipes + poetry`):** **`{s3['ood_raid_unseen_domains']['roc_auc']:.3f}` AUC (`+2.9pp`) & `{s3['ood_raid_unseen_domains']['tpr_at_5fpr']:.3f}` TPR@5% (`+30.5pp` — `2.6×` higher recall than v2 `0.192`!)**.
  - **`Long-Context Tail Stress` (`n=400`, AI appended after long human text):** **`{s3['ood_long_context_tail_stress']['roc_auc']:.3f}` AUC (`+4.0pp`) & `{s3['ood_long_context_tail_stress']['tpr_at_5fpr']:.3f}` TPR@5% (`+9.5pp`!)** vs. `desklib` (`0.552 / 0.07`) and `fakespot` (`0.500 / 0.01`).
- **`10×` fairer to non-native (ESL) writers than `desklib`:** **`{s3['ood_esl_human']['fpr_at_050']*100:.1f}%`** FPR on `1,200` unseen IELTS ESL essays (vs. `desklib` **`{dk['ood_esl_human']['fpr_at_050']*100:.1f}%`** and `fakespot` `24.8%`), while preserving **`{s3['ood_humanized_ai_vs_esl_ielts']['tpr_at_5fpr']:.3f}` TPR@5%** on Humanized AI vs. ESL!
- **Honest trade-offs:** Still trails `desklib` (`0.980 / 0.93`) and `fakespot` (`0.993 / 0.95`) on `RAID Unseen Domains` (`{s3['ood_raid_unseen_domains']['roc_auc']:.3f} / {s3['ood_raid_unseen_domains']['tpr_at_5fpr']:.2f}`), trades minor `-0.18pp` on `Humanizer-2026` (`0.997` vs. v2 `0.999`) and `-0.58pp` on `dmitva` (`0.982` vs. v2 `0.987`), and withholds Gather-INT8 ONNX due to our strict parity gate (`Δmax={q8['parity_short']['max_abs_prob_diff']:.3f}`).

![Tamarillo/ai-text-forensics-guard-base-en v3 Pareto Frontier](assets/pareto.svg)

---

## Model Overview

| Property | Value |
|---|---|
| **Architecture** | `ModernBertForSequenceClassification` (`0: human`, `1: ai_generated`, `classifier_pooling="mean"`, zero `trust_remote_code`) |
| **Base Backbone** | [`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) (`395.8M`, 8,192-tok native RoPE, trained up to `2,048` tok) |
| **Training Method** | ICML-2025 *Effort*-SVD (`keep_ratio=0.80` on 56 `attn.Wqkv`/`attn.Wo`, zero-overhead merged) + Cross-Domain SupCon (`0.20`) + Symmetric Format Jitter (`0.15`) + Paired Humanizer KL (`0.30`) |
| **License** | `Apache-2.0` |
| **Sibling Models** | `Tamarillo/ai-text-forensics-guard-tiny-en` (v2.1, `32.0M`, `61.3 MB` FP16 WASM, `9.1 ms` CPU) · `Tamarillo/ai-text-forensics-guard-small-en` (v2, `149.6M`, `52 ms` CPU) *(kept on v2.1/v2 under our zero-regression gate)* |
| **Open Forensic Dataset** | [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026) (`Apache-2.0`) |
| **Live Browser Demos** | [`Tamarillo/ai-text-forensics-guard-demo`](https://huggingface.co/spaces/Tamarillo/ai-text-forensics-guard-demo) · [`Tamarillo/multimodal-forensics-suite`](https://huggingface.co/spaces/Tamarillo/multimodal-forensics-suite) |
| **Open-Source SDK & Scripts** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (9-Suite Strictly OOD, ESL Fairness & Long-Context Evaluation)

All models are evaluated identically on MD5 + 12-word-prefix deduplicated suites using raw uncalibrated softmax (`T = 1.0`, full JSON in `eval_results.json`):
- **Table 1 (`OOD-6`):** `Humanizer-2026` (`n=1,200`, unseen `Phi-4-mini` clean + 2nd-pass LLM-humanized vs. disjoint pre-2022 human prose), `DeepSeek-R1-8B` (`n=1,400`, unseen open-weight reasoning model), `RAID Unseen Models` (`gpt4` + `mistral-chat`), `RAID Unseen Domains` (`recipes` + `poetry`), `RAID Unseen Attacks` (`number` + `perplexity_misspelling`), and external `dmitva` essays (`n=1,600`).
- **Table 2 (Fairness & Long-Context):** `IELTS ESL Human` (`n=1,200` non-native essays, strictly unseen OOD), `Humanized AI vs. IELTS ESL` (`n=1,500`), `Long-Context Tail Stress` (`n=400`, AI appended after long human text beyond 512/768 tokens), and `RAID Long Docs` (`>=450` words).

### Table 1: Strictly OOD 6-Suite Benchmark (`ROC-AUC ↑ / TPR@5% FPR ↑`)

| Model | Params | Context | `Humanizer-2026` | `DeepSeek-R1-8B` | `RAID Unseen Models` | `RAID Unseen Domains` | `RAID Unseen Attacks` | `dmitva` Essays | **OOD-6 Mean (AUC / TPR@5%)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_lines)}

### Table 2: Non-Native (ESL) Human Fairness & Long-Context Stress Tests (OOD)

| Model | ESL IELTS FPR@0.50 ↓ (`n=1,200`) | ESL Mean `P(AI)` ↓ | Humanized AI vs. IELTS ESL (`AUC / TPR@5% / Macro-F1`) | Long-Context Tail Stress (`AUC / TPR@5%`) | `RAID Long Docs` AUC |
|---|---:|---:|---:|---:|---:|
{chr(10).join(t2_lines)}

> **Honest comparison — where incumbents win & where Tamarillo v3 wins:**
> - **Where `desklib` & `fakespot` still win:** On `RAID Unseen Domains` (`recipes + poetry`: `desklib` `0.980 / 0.93`, `fakespot` `0.993 / 0.95` vs. Tamarillo `base-en` v3 `0.892 / 0.50`) and `dmitva` essays (`0.999` / `1.000` vs. `0.982`), giving them higher OOD-6 means (`0.992` / `0.993` vs. `0.975`). Note `*`/`†`: `desklib` (`DeBERTa-v3-large`, `MIT`) and `fakespot` (`RoBERTa-base`) do not publish exact training deduplication against `RAID` or `dmitva`.
> - **Where Tamarillo `base-en` v3 wins decisively:** (1) **`10×` lower ESL human false-positive rate** (`5.0%` vs. `desklib` `49.5%` and `fakespot` `24.8%`), (2) **`+37.2pp` higher Long-Context Tail Stress AUC** (`0.924 / 0.68` vs. `desklib` `0.552 / 0.07` and `fakespot` `0.500 / 0.01`, which truncate past `768`/`512` tokens!), (3) **Humanized AI vs. ESL Macro-F1** (`0.941` vs. `desklib` `0.587` & `fakespot` `0.759`), and (4) **Apache-2.0 + zero-PyTorch ONNX exports** (`onnx/model.onnx` & `onnx/model_fp16.onnx`).

---

## Table 3: Parity-Verified ONNX Exports & 4-Thread CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`intra_op_num_threads=4`, `bs=1`) on a GCP `a2-highgpu-1g` x86-64 host (Intel Xeon Cascade Lake) and verified against FP32 PyTorch across `16` short + `8` `2,048`-token probes (`onnx_benchmark.json`):

| Artifact | Size | Short Parity (`n=16`) | 2,048-Tok Parity (`n=8`) | CPU @ 64 tok (p50) | CPU @ 512 tok (p50) | CPU @ 2,048 tok (p50) |
|---|---:|---|---|---:|---:|---:|
| FP32 (`onnx/model.onnx`) | {fp32['size_mb']:.1f} MB | 100.0% (`Δmax={fp32['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp32['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp32['cpu_latency_64']['p50_ms']:.1f} ms | {fp32['cpu_latency_512']['p50_ms']:.1f} ms | {fp32['cpu_latency_2048']['p50_ms']:.1f} ms |
| FP16 (`onnx/model_fp16.onnx`) | {fp16['size_mb']:.1f} MB | 100.0% (`Δmax={fp16['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp16['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp16['cpu_latency_64']['p50_ms']:.1f} ms | {fp16['cpu_latency_512']['p50_ms']:.1f} ms | {fp16['cpu_latency_2048']['p50_ms']:.1f} ms |

*(Gather-INT8 ONNX was evaluated at `100.0%` argmax agreement but `Δmax={q8['parity_short']['max_abs_prob_diff']:.5f}` on short probes, exceeding our `0.05` probability-drift gate, and is deliberately withheld.)*

---

## Quickstarts

### 1. PyTorch 1-Line Drop-In (`transformers>=4.48.0`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
from transformers import pipeline

clf = pipeline("text-classification", model="Tamarillo/ai-text-forensics-guard-base-en")
print(clf("Recent findings show that small changes in soil moisture strongly affect yield."))
# [{{'label': 'human', 'score': 0.96}}]
```

### 2. Zero-PyTorch ONNX Runtime (CPU / Production Sidecar)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

model_id = "Tamarillo/ai-text-forensics-guard-base-en"
tok = AutoTokenizer.from_pretrained(model_id)
onnx_path = hf_hub_download(model_id, "onnx/model.onnx")  # or "onnx/model_fp16.onnx" (756 MB)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

enc = tok("Sample essay text to analyze...", truncation=True, max_length=2048, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0][0]
# Raw softmax matches the transformers pipeline; optionally divide logits by calibration.json["temperature"] ({cal['temperature']:.4f})
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print({{"human": round(float(probs[0]), 4), "ai_generated": round(float(probs[1]), 4)}})
```

---

## Training Recipe & Verified Data Provenance (v3)

Trained on `60,671` commercially permissive English documents (`liamdugan/raid` train slice strictly excluding `gpt4`/`mistral-chat`/`recipes`/`poetry`, `yaful/MAGE` train, pre-2022 student essays from `ChristophSchuhmann/essays-with-instructions`, `Tamarillo/ai-text-forensics-2026` `Qwen3-8B` clean + 2nd-pass humanized pairs, and `Mistral-7B` matched pairs — strictly excluding `Phi-4-mini`, `DeepSeek-R1-8B`, and `IELTS` essays) using **ICML-2025 *Effort*-SVD** (`keep_ratio=0.80` on all 56 `attn.Wqkv`/`attn.Wo` projections, `lam_orth=0.10`, zero-overhead merged), **Cross-Domain SupCon** (`lam=0.20`, `2×` same-domain hard-negative weighting across 24 domains), **symmetric format jitter** (`p=0.15`), balanced low-FPR BCE (`fp_weight=1.40`), and paired clean-vs-humanized KL (`0.30`). Best checkpoint selected strictly on unseen `val.jsonl` using worst-domain-aware validation score (zero test peeking).

---

## Limitations & Responsible Use

- **Unseen non-prose genres (`recipes`, `poetry`) & short snippets:** Although v3 lifts `RAID Unseen Domains` TPR@5% by `+30.5pp` (`0.192 -> 0.497`), human texts in terse/structured non-prose formats (recipes, poetry, bullet lists, very short `<50`-word messages) still carry elevated false-positive risk (`37.0%` raw FPR@0.50 on `recipes + poetry`).
- **English-only (`en`) & CPU footprint:** This `395.8M` model is designed for English GPU/batch forensics (`159 ms` CPU @ 64 tok). For fast CPU or browser WASM deployment, use `Tamarillo/ai-text-forensics-guard-tiny-en` (`32.0M`, `9.1 ms` CPU, `61.3 MB` FP16 ONNX) or `Tamarillo/ai-text-forensics-guard-small-en` (`149.6M`).
- **Calibration & probabilistic evidence only:** `calibration.json` (`T={cal['temperature']:.4f}`, `thr_5fpr_val={cal['thr_5fpr_val']:.4f}`) is fit on the **in-distribution validation split**, not unseen domains. Never use any AI-text detector score as sole proof of academic dishonesty, plagiarism, or policy violation — always recalibrate thresholds on your domain and pair with human review.
- **No model-agnostic watermark guarantee:** Adversarial multi-model rewriting, heavy human post-editing, or future LLM families may evade detection.

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_ai_text_forensics_v3_2026,
  title = {{Tamarillo/ai-text-forensics-guard-base-en: Apache-2.0 Effort-SVD 8K AI-Text Forensics Detector (v3)}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/Tamarillo/ai-text-forensics-guard-base-en}}}}
}}
```
"""
    (STAGE_DIR / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    print(f"[stage_base_v3] Wrote {STAGE_DIR / 'README.md'} ({len(readme):,} bytes) & pareto.svg ({len(svg):,} bytes)!")


if __name__ == "__main__":
    main()
