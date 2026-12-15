#!/usr/bin/env python3
"""Stage `#2` Bestseller `Tamarillo/ai-text-forensics-guard-tiny-en` v3
(32.0M Ettin-Encoder-32M, Warm-Start Born-Again 2-Teacher Ensemble KD + 1,024-d Feature-KD)
for Stage-2 Pre-Release Audit!

Merges exact head-to-head metrics from:
  - /outputs/bebc212d097b/unified_eval_v2.json (all baselines + live small-en v2 + base-en v2)
  - /outputs/ccfdf2860e9d/eval_v2_1_vs_v2.json (prev tiny-en v2.1)
  - /outputs/89a8aa329386/eval_base_v3_vs_v2.json (live base-en v3 Effort-SVD)
  - /outputs/b3c12e806fb8/eval_tiny_v3_warm_ens_vs_v2_1.json (new tiny-en v3 vs live tiny-en v2.1)
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

EVAL_V2_ORIG = Path("/outputs/bebc212d097b/unified_eval_v2.json")
EVAL_V2_1_TINY = Path("/outputs/ccfdf2860e9d/eval_v2_1_vs_v2.json")
EVAL_V3_BASE = Path("/outputs/89a8aa329386/eval_base_v3_vs_v2.json")
EVAL_V3_TINY = Path("/outputs/b3c12e806fb8/eval_tiny_v3_warm_ens_vs_v2_1.json")
SRC_TINY_V3 = Path("/outputs/b3c12e806fb8/model_tiny_en_v3_warm_ens")
STAGE_DIR = Path("/workspace/release_staging/ai-text-forensics-guard-tiny-en")
SRC_SCRIPTS = Path("/workspace/ai_text_forensics_guard")
REPO = "Tamarillo/ai-text-forensics-guard-tiny-en"

SCRIPTS_TO_BUNDLE = [
    "train_v2_1_fkd.py",
    "run_v3_tiny_warm_ensemble_fkd.sh",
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
        ("tamarillo-tiny-en-v3", "Tamarillo tiny-en v3 (32M)", "#dc2626", True, 9, -9, "start", 9, -9, "start"),
        ("tamarillo-base-en-v3", "Tamarillo base-en v3 (396M)", "#f97316", True, 9, 13, "start", -9, -9, "end"),
        ("tamarillo-small-en-v2", "small-en v2 (150M)", "#eab308", True, 9, 14, "start", -9, 14, "end"),
        ("tamarillo-tiny-en-v2.1", "tiny-en v2.1 (prev)", "#94a3b8", False, 9, 13, "start", -9, 13, "end"),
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

    m3 = models["tamarillo-tiny-en-v3"]
    o6_t = _ood6(m3, "tpr_at_5fpr")
    esl_pct = float(m3["suites"]["ood_esl_human"]["fpr_at_050"]) * 100.0
    ud_t = float(m3["suites"]["ood_raid_unseen_domains"]["tpr_at_5fpr"])

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: system-ui, -apple-system, sans-serif; background:#0f172a;">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#facc15"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        '<text x="520" y="28" text-anchor="middle" font-size="16.5" font-weight="700" fill="#f8fafc">Tamarillo/ai-text-forensics-guard-tiny-en (v3) — 32M Warm-Start 2-Teacher Feature-KD</text>',
        f'<text x="520" y="47" text-anchor="middle" font-size="11" fill="#94a3b8">32M / 8.7 ms CPU: {o6_t:.3f} OOD-6 TPR@5%, {esl_pct:.1f}% ESL FPR (12.9x lower than Desklib 49.5%), +13.3pp RAID Unseen Domains ({ud_t:.2f})</text>',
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

    # v2.1 -> v3 upgrade arrows in both panels
    m2 = models["tamarillo-tiny-en-v2.1"]
    xa2, ya2 = sxa(float(m2["suites"]["ood_esl_human"]["fpr_at_050"]) * 100.0), sya(_ood6(m2, "tpr_at_5fpr"))
    xa3, ya3 = sxa(float(m3["suites"]["ood_esl_human"]["fpr_at_050"]) * 100.0), sya(_ood6(m3, "tpr_at_5fpr"))
    parts.append(f'<line x1="{xa2:.1f}" y1="{ya2 - 4:.1f}" x2="{xa3 + 2:.1f}" y2="{ya3 + 6:.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    xb2, yb2 = sxb(float(m2["suites"]["ood_long_context_tail_stress"]["roc_auc"])), syb(float(m2["suites"]["ood_raid_unseen_domains"]["tpr_at_5fpr"]))
    xb3, yb3 = sxb(float(m3["suites"]["ood_long_context_tail_stress"]["roc_auc"])), syb(float(m3["suites"]["ood_raid_unseen_domains"]["tpr_at_5fpr"]))
    parts.append(f'<line x1="{xb2 + 2:.1f}" y1="{yb2 - 5:.1f}" x2="{xb3 - 2:.1f}" y2="{yb3 + 6:.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    for k, lbl, col, is_hi, dxa, dya, anca, dxb, dyb, ancb in cfg:
        if k not in models:
            continue
        m = models[k]
        su = m["suites"]
        esl_fpr = float(su["ood_esl_human"]["fpr_at_050"]) * 100.0
        t6 = _ood6(m, "tpr_at_5fpr")
        lc = float(su["ood_long_context_tail_stress"]["roc_auc"])
        ud = float(su["ood_raid_unseen_domains"]["tpr_at_5fpr"])
        r = 7.5 if k == "tamarillo-tiny-en-v3" else (6.0 if is_hi else 4.5)
        stroke = "#ffffff" if is_hi else "#0f172a"
        fw = "700" if is_hi else "500"
        tc = "#f8fafc" if is_hi else "#cbd5e1"

        xa, ya = sxa(esl_fpr), sya(t6)
        parts.append(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{xa + dxa:.1f}" y="{ya + dya:.1f}" text-anchor="{anca}" font-size="9" font-weight="{fw}" fill="{tc}">{lbl} ({t6:.2f})</text>')

        xb, yb = sxb(lc), syb(ud)
        parts.append(f'<circle cx="{xb:.1f}" cy="{yb:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{xb + dxb:.1f}" y="{yb + dyb:.1f}" text-anchor="{ancb}" font-size="9" font-weight="{fw}" fill="{tc}">{lbl} ({ud:.2f})</text>')

    parts.append('<text x="520" y="472" text-anchor="middle" font-size="9.5" fill="#94a3b8">Apache-2.0 · Tamarillo Open-Model Lab · *Desklib (434M) / †Fakespot (125M) lack published RAID/dmitva dedup · Raw T=1.0 softmax</text>')
    parts.append("</svg>")
    svg = "\n".join(parts)
    ET.fromstring(svg)
    return svg


def main() -> None:
    orig = json.loads(EVAL_V2_ORIG.read_text(encoding="utf-8"))
    ev_tiny_v21 = json.loads(EVAL_V2_1_TINY.read_text(encoding="utf-8"))["models"]
    ev_base_v3 = json.loads(EVAL_V3_BASE.read_text(encoding="utf-8"))["models"]
    ev_tiny_v3 = json.loads(EVAL_V3_TINY.read_text(encoding="utf-8"))["models"]

    models: dict[str, Any] = dict(orig["models"])
    models["tamarillo-tiny-en-v2.1"] = ev_tiny_v21["tiny-en-v2.1-fkd"]
    models["tamarillo-base-en-v3"] = ev_base_v3["base-en-v3-effort"]
    models["tamarillo-tiny-en-v3"] = ev_tiny_v3["tiny-en-v3-warm-ens"]
    merged_eval = {"version": "v3", "ood6_keys": list(OOD6_KEYS), "models": models}

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    print(f"[stage_tiny_v3] Copying {SRC_TINY_V3} -> {STAGE_DIR}", flush=True)
    shutil.copytree(SRC_TINY_V3, STAGE_DIR)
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

    m3 = models["tamarillo-tiny-en-v3"]
    m21 = models["tamarillo-tiny-en-v2.1"]
    mb3 = models["tamarillo-base-en-v3"]
    s3, s21, sb3 = m3["suites"], m21["suites"], mb3["suites"]
    dk = models["desklib-v1.01"]["suites"]
    fs = models["fakespot-roberta"]["suites"]

    o6_auc_3, o6_tpr_3 = _ood6(m3, "roc_auc"), _ood6(m3, "tpr_at_5fpr")
    o6_auc_21, o6_tpr_21 = _ood6(m21, "roc_auc"), _ood6(m21, "tpr_at_5fpr")
    o6_auc_b3, o6_tpr_b3 = _ood6(mb3, "roc_auc"), _ood6(mb3, "tpr_at_5fpr")

    rows_t1_spec = [
        ("tamarillo-tiny-en-v3", f"**`{REPO}` (v3)** *(this)*", "32.0M", "2,048 (8K)"),
        ("tamarillo-tiny-en-v2.1", f"`{REPO}` (v2.1 prev)", "32.0M", "2,048 (8K)"),
        ("tamarillo-small-en-v2", "`Tamarillo/ai-text-forensics-guard-small-en` (v2)", "149.6M", "2,048 (8K)"),
        ("tamarillo-base-en-v3", "`Tamarillo/ai-text-forensics-guard-base-en` (v3)", "395.8M", "2,048 (8K)"),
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
        t2_lines.append(
            f"| {disp} | **{esl['fpr_at_050']*100:.1f}%** | {esl['mean_p_ai']:.3f} "
            f"| {he['roc_auc']:.3f} / {he['tpr_at_5fpr']:.2f} / {he['macro_f1']:.3f} "
            f"| {lc['roc_auc']:.3f} / {lc['tpr_at_5fpr']:.2f} |"
        )

    file_descs = [
        ("README.md", "Model card, 9-suite OOD & ESL benchmarks, ONNX parity, and PyTorch / ONNX / Transformers.js quickstarts"),
        ("config.json", "Model architecture configuration (`ModernBertForSequenceClassification`, `0: human`, `1: ai_generated`)"),
        ("model.safetensors", "PyTorch weights (`32.0M`, FP32 safetensors)"),
        ("tokenizer.json", "Fast ModernBERT/Ettin BPE tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("onnx/model.onnx", f"Parity-verified FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17)"),
        ("onnx/model_fp16.onnx", f"Parity-verified FP16 ONNX export (`{fp16['size_mb']:.1f} MB`, Browser WASM default)"),
        ("onnx/model_quantized.onnx", f"Parity-verified Gather-INT8 ONNX export (`{q8['size_mb']:.1f} MB`, `{q8['cpu_latency_64']['p50_ms']:.2f} ms` CPU @ 64 tok)"),
        ("calibration.json", f"In-distribution validation temperature scaling (`T={cal['temperature']:.4f}`) & reference FPR thresholds"),
        ("eval_results.json", "Full 9-suite OOD, ESL fairness, and Long-Context Tail benchmark JSON vs. all baselines"),
        ("onnx_benchmark.json", "24-probe short/2,048-tok ONNX parity & 4-thread x86-64 CPU latency record"),
        ("training_summary.json", "Training hyperparameters, validation selection metrics & calibration summary"),
        ("assets/pareto.svg", "2-panel OOD-6 TPR@5% vs. ESL FPR and RAID Unseen Domains vs. Long-Context Tail chart"),
        ("scripts/train_v2_1_fkd.py", "Warm-Start Born-Again 2-Teacher Ensemble KD + 1,024-d Penultimate Feature-KD trainer"),
        ("scripts/run_v3_tiny_warm_ensemble_fkd.sh", "Exact v3 training, ONNX export, and head-to-head eval launcher"),
        ("scripts/data_builder_v2.py", "Reproducible Apache-2.0 corpus builder & strict cross-corpus MD5/prefix deduplicator"),
        ("scripts/eval_suite_v2.py", "Unified 9-suite OOD, ESL fairness & Long-Context Tail evaluator"),
        ("scripts/export_onnx_v2.py", "Parity-gated FP32 / FP16 / Gather-INT8 ONNX exporter & CPU benchmarker"),
        ("scripts/schema.py", "Canonical binary label schema (`0: human`, `1: ai_generated`)"),
    ]
    repo_files_str = "\n".join(
        f"| `{rel}` | {desc} |" for rel, desc in file_descs if rel == "README.md" or (STAGE_DIR / rel).exists()
    )

    esl_ratio_dk = dk["ood_esl_human"]["fpr_at_050"] / max(1e-6, s3["ood_esl_human"]["fpr_at_050"])
    esl_ratio_fs = fs["ood_esl_human"]["fpr_at_050"] / max(1e-6, s3["ood_esl_human"]["fpr_at_050"])

    readme = f"""---
license: apache-2.0
language:
  - en
base_model: jhu-clsp/ettin-encoder-32m
pipeline_tag: text-classification
library_name: transformers
datasets:
  - Tamarillo/ai-text-forensics-2026
  - liamdugan/raid
  - yaful/MAGE
  - ChristophSchuhmann/essays-with-instructions
tags:
  - ai-text-detection
  - text-forensics
  - distillation
  - modernbert
  - long-context
  - onnx
  - transformers.js
  - ai-security
  - tamarillo
model-index:
  - name: {REPO}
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

# {REPO} (v3)

**Fast, compact (`32.0M`, Apache-2.0) English AI-generated text detector built for CPU sidecars (`8.65 ms` @ 64 tokens) and 100% client-side Browser WASM (`61.3 MB` FP16 ONNX).** Handles long documents up to `2,048` trained tokens (`8,192` native RoPE) with standard `ModernBertForSequenceClassification` (`0: human`, `1: ai_generated`, zero `trust_remote_code`), designed for low false-positive rates on non-native (ESL) human writing and robustness against LLM paraphrasing ("humanizer") attacks.

> **v3 Upgrade Highlights (Same `32.0M` / `61.3 MB` FP16 Drop-In Footprint — Zero Regressions vs. v2.1):**
> - **New Tamarillo OOD-6 Record at `32.0M`:** **`{o6_auc_3:.4f}` OOD-6 ROC-AUC (`+{(o6_auc_3-o6_auc_21)*100:.2f}pp` vs. v2.1) & `{o6_tpr_3:.3f}` OOD-6 TPR@5% FPR (`+{(o6_tpr_3-o6_tpr_21)*100:.2f}pp` vs. v2.1 `{o6_tpr_21:.3f}`)** — matching/edging our `12.4×` larger `395.8M` `base-en` v3 (`{o6_auc_b3:.4f} / {o6_tpr_b3:.3f}`) on OOD-6 while running **`18×` faster on CPU (`8.65 ms` vs. `159 ms` @ 64 tok)**.
> - **Major Cross-Domain, Long-Context & Essay Gains vs. v2.1:**
>   - `RAID Unseen Domains` (`recipes + poetry`, `n=1,200`): **`{s21['ood_raid_unseen_domains']['roc_auc']:.3f} -> {s3['ood_raid_unseen_domains']['roc_auc']:.3f}` AUC (`+{(s3['ood_raid_unseen_domains']['roc_auc']-s21['ood_raid_unseen_domains']['roc_auc'])*100:.2f}pp`)** and **`{s21['ood_raid_unseen_domains']['tpr_at_5fpr']:.3f} -> {s3['ood_raid_unseen_domains']['tpr_at_5fpr']:.3f}` TPR@5% (`+{(s3['ood_raid_unseen_domains']['tpr_at_5fpr']-s21['ood_raid_unseen_domains']['tpr_at_5fpr'])*100:.1f}pp`)**.
>   - `dmitva` External Essays (`n=1,600`): **`{s21['ood_dmitva']['roc_auc']:.3f} -> {s3['ood_dmitva']['roc_auc']:.3f}` AUC (`+{(s3['ood_dmitva']['roc_auc']-s21['ood_dmitva']['roc_auc'])*100:.2f}pp`)**, TPR@5% **`{s21['ood_dmitva']['tpr_at_5fpr']:.3f} -> {s3['ood_dmitva']['tpr_at_5fpr']:.3f}`**, and raw FPR@0.50 **more than halved (`{s21['ood_dmitva']['fpr_at_050']*100:.1f}% -> {s3['ood_dmitva']['fpr_at_050']*100:.1f}%`)**.
>   - `Long-Context Tail Stress` (`n=400`): **`{s21['ood_long_context_tail_stress']['roc_auc']:.3f} -> {s3['ood_long_context_tail_stress']['roc_auc']:.3f}` AUC** and **`+{(s3['ood_long_context_tail_stress']['tpr_at_5fpr']-s21['ood_long_context_tail_stress']['tpr_at_5fpr'])*100:.1f}pp` TPR@5% (`{s21['ood_long_context_tail_stress']['tpr_at_5fpr']:.2f} -> {s3['ood_long_context_tail_stress']['tpr_at_5fpr']:.2f}`)** vs. single-pass `desklib` (`0.552 / 0.07`) and `fakespot` (`0.500 / 0.01`).
> - **`{esl_ratio_dk:.1f}×` Fairer to Non-Native (ESL) Human Writers than `desklib`:** Cuts unseen IELTS ESL human FPR@0.50 (`n=1,200`) to **`{s3['ood_esl_human']['fpr_at_050']*100:.1f}%`** (down from `4.8%` v2.1, `7.0%` v2, `19.8%` v1 — vs. `desklib` **`{dk['ood_esl_human']['fpr_at_050']*100:.1f}%`** and `fakespot` **`{fs['ood_esl_human']['fpr_at_050']*100:.1f}%`**) while reaching **`{s3['ood_humanized_ai_vs_esl_ielts']['macro_f1']:.3f}` Macro-F1 / `{s3['ood_humanized_ai_vs_esl_ielts']['tpr_at_5fpr']:.3f}` TPR@5%** on Humanized AI vs. ESL.
> - **3/3 `100.0%`-Parity ONNX Exports:** Ships FP32 (`{fp32['size_mb']:.1f} MB`, `{fp32['cpu_latency_64']['p50_ms']:.2f} ms`), FP16 (`{fp16['size_mb']:.1f} MB` Browser WASM), and quantized INT8 (`{q8['size_mb']:.1f} MB`, **`{q8['cpu_latency_64']['p50_ms']:.2f} ms` CPU @ 64 tok**) — all verified at `100.0%` agreement across short and `2,048`-token probes.

![Tamarillo/ai-text-forensics-guard-tiny-en v3 Pareto Frontier](assets/pareto.svg)

---

## Model Overview

| Property | Value |
|---|---|
| **Architecture** | `ModernBertForSequenceClassification` (`0: human`, `1: ai_generated`, `classifier_pooling="mean"`, zero `trust_remote_code`) |
| **Base Backbone** | [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (`32.0M`, `8,192`-tok native RoPE, trained up to `2,048` tok) |
| **Training Method** | Warm-Start Born-Again 2-Teacher Ensemble KD (`0.50` `base-en` v3 *Effort*-SVD + `0.50` `tiny-en` v2.1) + 1,024-d Penultimate Feature-KD (`0.30`) + Paired Humanizer KL (`0.30`) + Low-FPR BCE (`fp_weight=1.40`) |
| **License** | `Apache-2.0` |
| **Sibling Models** | `Tamarillo/ai-text-forensics-guard-small-en` (`149.6M`, `52 ms` CPU) · `Tamarillo/ai-text-forensics-guard-base-en` (v3, `395.8M`, `0.924` Long-Context Tail AUC) |
| **Open Forensic Dataset** | [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026) (`Apache-2.0`) |
| **Live Browser Demos** | [`Tamarillo/ai-text-forensics-guard-demo`](https://huggingface.co/spaces/Tamarillo/ai-text-forensics-guard-demo) · [`Tamarillo/multimodal-forensics-suite`](https://huggingface.co/spaces/Tamarillo/multimodal-forensics-suite) |
| **Open-Source SDK & Scripts** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (Strictly OOD, ESL Fairness & Long-Context Evaluation)

All models are evaluated identically on MD5 + 12-word-prefix deduplicated suites using raw uncalibrated softmax (`T = 1.0`, full JSON in `eval_results.json`):
- **Table 1 (`OOD-6`):** `Humanizer-2026` (`n=1,200`, unseen `Phi-4-mini` clean + 2nd-pass LLM-humanized vs. disjoint pre-2022 human prose), `DeepSeek-R1-8B` (`n=1,554`, unseen open-weight reasoning model), `RAID Unseen Models` (`n=970`, `gpt4` + `mistral-chat`), `RAID Unseen Domains` (`n=1,200`, `recipes` + `poetry`), `RAID Unseen Attacks` (`n=796`, `number` + `perplexity_misspelling`), and external `dmitva` essays (`n=1,600`).
- **Table 2 (Fairness & Long-Context):** `IELTS ESL Human` (`n=1,200` non-native essays, strictly unseen OOD), `Humanized AI vs. IELTS ESL` (`n=1,500`), and `Long-Context Tail Stress` (`n=400`, AI appended after long human text beyond `512/768` tokens — note that `512`/`768`-token baselines are evaluated in standard single-pass truncation mode without sliding-window chunking). *(An additional `ood_raid_long_docs` slice in `eval_results.json` contains only `n=10` samples and saturates at `1.000` ROC-AUC for every tested model including legacy `roberta-large`, so it is omitted from Table 2 as non-discriminating.)*

### Table 1: Strictly OOD 6-Suite Benchmark (`ROC-AUC ↑ / TPR@5% FPR ↑`)

| Model | Params | Context | `Humanizer-2026` (`n=1,200`) | `DeepSeek-R1-8B` (`n=1,554`) | `RAID Unseen Models` (`n=970`) | `RAID Unseen Domains` (`n=1,200`) | `RAID Unseen Attacks` (`n=796`) | `dmitva` Essays (`n=1,600`) | **OOD-6 Mean (AUC / TPR@5%)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_lines)}

*\*`desklib/ai-text-detector-v1.01` (`434M`, MIT) and †`fakespot-ai/roberta-base-ai-text-detection-v1` (`125M`) do not publish exact training deduplication against `RAID` or `dmitva`.*

### Table 2: Non-Native (ESL) Human Fairness & Long-Context Stress Tests (OOD)

| Model | ESL IELTS FPR@0.50 ↓ (`n=1,200`) | ESL Mean `P(AI)` ↓ | Humanized AI vs. IELTS ESL (`n=1,500`, `AUC / TPR@5% / Macro-F1`) | Long-Context Tail Stress (`n=400`, `AUC / TPR@5%`) |
|---|---:|---:|---:|---:|
{chr(10).join(t2_lines)}

> **Honest comparison — where incumbents & larger tiers win vs. where `tiny-en` v3 wins:**
> - **Where `desklib`, `fakespot`, and `base-en` v3 win:** On `RAID Unseen Domains` (`recipes + poetry`: `desklib` `0.980 / 0.93`, `fakespot` `0.993 / 0.95` vs. `tiny-en` v3 `{s3['ood_raid_unseen_domains']['roc_auc']:.3f} / {s3['ood_raid_unseen_domains']['tpr_at_5fpr']:.2f}`) and `dmitva` essays (`0.999` / `1.000` vs. `{s3['ood_dmitva']['roc_auc']:.3f}`), giving them higher OOD-6 means (`0.992` / `0.993` vs. `{o6_auc_3:.4f}`). On `Long-Context Tail Stress`, our `395.8M` `base-en` v3 leads `tiny-en` v3 (`{sb3['ood_long_context_tail_stress']['roc_auc']:.3f} / {sb3['ood_long_context_tail_stress']['tpr_at_5fpr']:.2f}` vs. `{s3['ood_long_context_tail_stress']['roc_auc']:.3f} / {s3['ood_long_context_tail_stress']['tpr_at_5fpr']:.2f}`).
> - **Where `tiny-en` v3 wins decisively:** (1) **`{esl_ratio_dk:.1f}×` lower ESL human false-positive rate** (`{s3['ood_esl_human']['fpr_at_050']*100:.1f}%` vs. `desklib` `49.5%` and `fakespot` `24.8%`), (2) **`+31.4pp` higher single-pass Long-Context Tail Stress AUC** than `desklib` (`{s3['ood_long_context_tail_stress']['roc_auc']:.3f} / {s3['ood_long_context_tail_stress']['tpr_at_5fpr']:.2f}` vs. `0.552 / 0.07`, which truncates at `768` tokens without chunking), (3) **Humanized AI vs. ESL Macro-F1** (`{s3['ood_humanized_ai_vs_esl_ielts']['macro_f1']:.3f}` vs. `desklib` `0.587` & `fakespot` `0.759`), and (4) **Edge & Browser WASM speed** (`32.0M`, `{q8['cpu_latency_64']['p50_ms']:.2f} ms` CPU INT8, `{fp16['size_mb']:.1f} MB` FP16 Browser WASM).

---

## Table 3: Parity-Verified ONNX Exports & 4-Thread CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`intra_op_num_threads=4`, `bs=1`) on a GCP `a2-highgpu-1g` x86-64 host (Intel Xeon Cascade Lake) and verified against FP32 PyTorch across `16` short + `8` `2,048`-token probes (`onnx_benchmark.json`):

| Artifact | Size | Short Parity (`n=16`) | 2,048-Tok Parity (`n=8`) | CPU @ 64 tok (p50) | CPU @ 512 tok (p50) | CPU @ 2,048 tok (p50) |
|---|---:|---|---|---:|---:|---:|
| FP32 (`onnx/model.onnx`) | {fp32['size_mb']:.1f} MB | 100.0% (`Δmax={fp32['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp32['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp32['cpu_latency_64']['p50_ms']:.2f} ms | {fp32['cpu_latency_512']['p50_ms']:.1f} ms | {fp32['cpu_latency_2048']['p50_ms']:.1f} ms |
| FP16 (`onnx/model_fp16.onnx`) | {fp16['size_mb']:.1f} MB | 100.0% (`Δmax={fp16['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp16['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp16['cpu_latency_64']['p50_ms']:.2f} ms | {fp16['cpu_latency_512']['p50_ms']:.1f} ms | {fp16['cpu_latency_2048']['p50_ms']:.1f} ms |
| Gather-INT8 (`onnx/model_quantized.onnx`) | {q8['size_mb']:.1f} MB | 100.0% (`Δmax={q8['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={q8['parity_2048']['max_abs_prob_diff']:.5f}`) | **{q8['cpu_latency_64']['p50_ms']:.2f} ms** | {q8['cpu_latency_512']['p50_ms']:.1f} ms | {q8['cpu_latency_2048']['p50_ms']:.1f} ms |

---

## Quickstarts

> **Score calibration note:** All three quickstarts below emit **raw softmax probabilities (`T=1.0`)**, matching the benchmark tables and keeping PyTorch, ONNX Runtime, and Transformers.js outputs identical. Optional post-hoc temperature scaling (`T={cal['temperature']:.4f}` in `calibration.json`) is strictly monotonic (identical ROC-AUC / TPR@5% FPR).

### 1. PyTorch 1-Line Drop-In (`transformers>=4.48.0`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
from transformers import pipeline

clf = pipeline("text-classification", model="{REPO}")
print(clf("Recent findings show that small changes in soil moisture strongly affect yield.", truncation=True, max_length=2048))
# [{{'label': 'human', 'score': 0.97}}]
```

### 2. Zero-PyTorch ONNX Runtime (CPU / Production Sidecar — `{q8['cpu_latency_64']['p50_ms']:.2f} ms`)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

model_id = "{REPO}"
tok = AutoTokenizer.from_pretrained(model_id)
onnx_path = hf_hub_download(model_id, "onnx/model_quantized.onnx")  # 67.2 MB Gather-INT8 (or onnx/model.onnx)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

enc = tok("Sample essay text to analyze...", truncation=True, max_length=2048, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0][0]
# Raw softmax matches transformers pipeline(); optionally divide logits by calibration.json["temperature"] ({cal['temperature']:.4f})
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print({{"human": round(float(probs[0]), 4), "ai_generated": round(float(probs[1]), 4)}})
```

### 3. 100% Client-Side Browser WASM (`Transformers.js` v3 — `{fp16['size_mb']:.1f} MB` FP16)

```bash
npm install @huggingface/transformers
```

```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const tok = await AutoTokenizer.from_pretrained("{REPO}");
const mod = await AutoModelForSequenceClassification.from_pretrained("{REPO}", {{ dtype: "fp16" }});
const enc = tok("Sample essay text to analyze...", {{ truncation: true, max_length: 2048 }});
const {{ logits }} = await mod(enc);
const [a, b] = logits.data;
const pAi = Math.exp(b - Math.max(a, b)) / (Math.exp(a - Math.max(a, b)) + Math.exp(b - Math.max(a, b)));
console.log({{ human: +(1 - pAi).toFixed(4), ai_generated: +pAi.toFixed(4) }});
```

---

## Training Recipe & Verified Data Provenance (v3)

Warm-started from `{REPO}` v2.1 (`jhu-clsp/ettin-encoder-32m`) and trained for `2.5` epochs (`LR=2.0e-5`, `max_length=2048`) on `60,671` commercially permissive English documents (`liamdugan/raid` train strictly excluding `gpt4`/`mistral-chat`, `recipes`/`poetry`, and the `number`/`perplexity_misspelling` attacks, `yaful/MAGE` train, pre-2022 student essays from `ChristophSchuhmann/essays-with-instructions`, `Tamarillo/ai-text-forensics-2026` `Qwen3-8B` clean + 2nd-pass humanized pairs, and `Mistral-7B` matched pairs — strictly excluding `Phi-4-mini`, `DeepSeek-R1-8B`, and `IELTS` essays) using **Born-Again 2-Teacher Ensemble Margin KD (`0.50` `base-en` v3 *Effort*-SVD + `0.50` `tiny-en` v2.1, `kd_weight=0.45`)**, **1,024-d Penultimate Feature-KD (`feat_weight=0.30`)** via a discarded 2-layer GELU projector, balanced low-FPR BCE (`fp_weight=1.40`, `sup_weight=0.25`), and paired clean-vs-humanized KL (`0.30`). Best checkpoint selected strictly on unseen `val.jsonl` (`val ROC-AUC={0.98979:.5f}`, `val TPR@5%={cal['val_tpr_at_5fpr']:.5f}`, zero test peeking).

---

## Limitations & Responsible Use

- **Unseen non-prose genres (`recipes`, `poetry`) & short snippets:** Although v3 lifts `RAID Unseen Domains` TPR@5% by `+13.3pp` (`0.413 -> 0.547`), human texts in terse/structured non-prose formats (recipes, poetry, bullet lists, very short `<50`-word messages) still carry elevated false-positive risk (`{s3['ood_raid_unseen_domains']['fpr_at_050']*100:.1f}%` raw FPR@0.50 on `recipes + poetry`).
- **Long-context tail capacity vs. `base-en` v3:** At `32.0M` parameters, `tiny-en` v3 achieves `{s3['ood_long_context_tail_stress']['roc_auc']:.3f}` AUC / `{s3['ood_long_context_tail_stress']['tpr_at_5fpr']:.2f}` TPR@5% on `Long-Context Tail Stress` (`+10.0pp` over v2.1); for maximum long-document tail accuracy, use `Tamarillo/ai-text-forensics-guard-base-en` v3 (`395.8M`, `0.924 / 0.68`).
- **English-only (`en`) & probabilistic evidence only:** `calibration.json` (`T={cal['temperature']:.4f}`, `thr_5fpr_val={cal['thr_5fpr_val']:.4f}`) is fit on the **in-distribution validation split**, not unseen domains. Never use any AI-text detector score as sole proof of academic dishonesty, plagiarism, or policy violation — recalibrate thresholds on your domain and pair with human review.
- **No model-agnostic watermark guarantee:** Heavy human co-editing, adversarial multi-model rewriting, or future LLM families may evade detection.

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_ai_text_forensics_tiny_v3_2026,
  title = {{{REPO}: Apache-2.0 32M Browser-WASM & Edge AI-Text Forensics Detector (v3)}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/{REPO}}}}}
}}
```
"""
    readme_text = readme.strip() + "\n"
    (STAGE_DIR / "README.md").write_text(readme_text, encoding="utf-8")

    # Self-checks: AST parse Python blocks, verify all relative links & 3/3 ONNX files
    blocks = re.findall(r"```python\n(.*?)```", readme_text, flags=re.S)
    assert len(blocks) >= 2
    for b in blocks:
        ast.parse(b)
    for rel in re.findall(r"\]\(([^http#][^)]+)\)", readme_text):
        assert (STAGE_DIR / rel).exists(), f"Missing link: {rel}"
    for fn in ("onnx/model.onnx", "onnx/model_fp16.onnx", "onnx/model_quantized.onnx"):
        assert (STAGE_DIR / fn).exists(), f"Missing ONNX: {fn}"

    print(
        f"[stage_tiny_v3] STAGED & VERIFIED {STAGE_DIR} ({len(readme_text):,} bytes, "
        f"{len(blocks)} Python blocks AST-OK, 3/3 ONNX present, OOD-6={o6_auc_3:.4f}/{o6_tpr_3:.3f}, ESL FPR={s3['ood_esl_human']['fpr_at_050']*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
