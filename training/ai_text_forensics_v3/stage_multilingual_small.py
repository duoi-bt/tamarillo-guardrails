"""Stage NEW 44th Open Model Tamarillo/ai-text-forensics-guard-small (140.6M mmBERT-small,
10 languages, 8K native RoPE, 3/3 parity-verified ONNX) with:
  - Crisp 2-panel SVG Pareto chart (assets/pareto.svg)
  - Stage-2-audit-ready README.md cleanly separating External Public Multilingual OOD (Table 1),
    Generator-Disjoint 10-Lang Phi-4 2026 Diagnostic (Table 2), and English OOD-6 + ESL FPR (Table 3)
  - Built-in SVG XML, YAML tag, Python AST, and zero-dangling-backticked-path self-verification
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

LANGS_10 = ["en", "de", "es", "fr", "pt", "ru", "ar", "hi", "ja", "zh"]
REQUIRED_TAGS = {
    "ai-text-detection",
    "ai-text-detector",
    "ai-content-detector",
    "ai-content-detection",
    "ai-generated-text",
    "generated-text-detection",
    "llm-detection",
    "ai-detector",
    "ai-detection",
    "multilingual",
    "onnx",
    "transformers.js",
    "tamarillo",
}


def _fmt(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v) * 100:.1f}%"


def build_pareto_svg(models: dict[str, Any], out_svg: Path) -> None:
    cfg = {
        "tamarillo-small-multilingual": ("Tamarillo small-ML (141M, 10L)", "#f97316", True, -195, -10, 10, -8),
        "tamarillo-tiny-en-v3": ("Tamarillo tiny-en (32M, EN)", "#ef4444", True, 10, 4, 10, 12),
        "tamarillo-base-en-v3": ("Tamarillo base-en (396M, EN)", "#eab308", True, -205, 14, 10, -8),
        "yaya36095-xlmr": ("yaya36095 XLM-R (278M, ML)", "#38bdf8", False, -185, -8, 10, -8),
        "bibbbu-xlmr": ("bibbbu XLM-R (278M, ML)", "#22d3ee", False, -175, 14, -185, -8),
        "desklib-v1.01": ("desklib v1.01 (434M, EN)", "#f472b6", False, -175, -8, 10, 14),
    }

    W, H = 980, 480
    mt, ph, pw = 84.0, 324.0, 402.0
    x_left, x_right = 68.0, 546.0

    min_x, max_x = math.log10(22.0), math.log10(600.0)
    def sx(base_x: float, pm: float) -> float:
        return base_x + ((math.log10(max(22.0, min(600.0, pm))) - min_x) / (max_x - min_x)) * pw

    def sx_fpr(fpr_pct: float) -> float:
        return x_right + (max(0.0, min(100.0, fpr_pct)) / 100.0) * pw

    def sy(v: float, lo: float = 0.30, hi: float = 1.00) -> float:
        return mt + (1.0 - (max(lo, min(hi, v)) - lo) / (hi - lo)) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W/2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/ai-text-forensics-guard-small — External Multilingual OOD Pareto Frontier</text>',
        f'<text x="{W/2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">Strictly External Zero-Touch OOD (SemEval-2024 Task 8 ML Test + Human_vs_AI_Portuguese; n=3,400) · Apache-2.0</text>',
    ]

    # Panel A: External 2-Suite Multilingual OOD Mean AUC vs Params
    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{mt-22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. External Multilingual OOD AUC vs. Params</text>')
    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{mt-7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (Mean AUC: SemEval-2024 ML + Portuguese)</text>')
    for yv in [0.40, 0.55, 0.70, 0.85, 0.95]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left+pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left-8:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [32, 140, 280, 435]:
        xx = sx(x_left, xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    # Panel B: SemEval-2024 ML Test F1@0.50 vs Human FPR (%)
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{mt-22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. SemEval-2024 ML F1@0.50 vs. Human FPR (%)</text>')
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{mt-7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (high F1 + low false-accusation rate)</text>')
    for yv in [0.40, 0.55, 0.70, 0.85, 0.95]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right+pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right-8:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 25, 50, 75, 100]:
        xx = sx_fpr(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    pts_a, pts_b = [], []
    for k, (label, color, is_tam, dxa, dya, dxb, dyb) in cfg.items():
        m = models.get(k)
        if not m or "error" in m:
            continue
        pm = float(m.get("params_m") or 140.6)
        va = float(m["ext_ml2_mean_auc"])
        se = m["suites"]["ext_semeval2024_ml"]
        vb = float(se["f1_050"])
        fpr_b = float(se["fpr_050"]) * 100.0
        pts_a.append((label, pm, va, color, is_tam, dxa, dya))
        pts_b.append((label, fpr_b, vb, color, is_tam, dxb, dyb))

    par, best = [], -1.0
    for p in sorted(pts_a, key=lambda x: x[1]):
        if p[2] > best:
            par.append(p)
            best = p[2]
    if len(par) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx(x_left, p[1]):.1f},{sy(p[2]):.1f}" for p in par)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for label, pm, score, color, is_tam, dx, dy in pts_a:
        x, y = sx(x_left, pm), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="8.4" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    for label, fpr, score, color, is_tam, dx, dy in pts_b:
        x, y = sx_fpr(fpr), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="8.2" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}, {fpr:.1f}%]</text>')

    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{H-18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{H-18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">SemEval-2024 ML Human FPR@0.50 (%) ←</text>')
    lines.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt+ph/2:.1f})">External Multilingual OOD Metric →</text>')
    lines.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def build_readme(model_dir: Path, ev_models: dict[str, Any], ox: dict[str, Any], ts: dict[str, Any]) -> str:
    me = ev_models["tamarillo-small-multilingual"]
    su = me["suites"]
    arts = ox["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts.get("fp16"), arts.get("int8")
    def _fn(a: dict[str, Any] | None) -> str:
        return str((a or {}).get("filename") or (a or {}).get("file") or "")
    has_fp16 = bool(fp16 and fp16.get("passed_gate") and (model_dir / _fn(fp16)).exists())
    has_q8 = bool(q8 and q8.get("passed_gate") and (model_dir / _fn(q8)).exists())
    cpu_file = _fn(q8) if has_q8 else _fn(fp32)
    wasm_dtype = "q8" if has_q8 else ("fp16" if has_fp16 else "fp32")
    wasm_mb = q8["size_mb"] if has_q8 else (fp16["size_mb"] if has_fp16 else fp32["size_mb"])
    onnx_cnt = sum(1 for a in (fp32, fp16, q8) if a and a.get("passed_gate") and (model_dir / _fn(a)).exists())

    order = [
        ("tamarillo-small-multilingual", "**Tamarillo `small` (Multilingual, 10L)** *(this)*", "140.6M", "2,048 (8K)"),
        ("tamarillo-tiny-en-v3", "`Tamarillo tiny-en` (v3, EN)", "32.0M", "2,048 (8K)"),
        ("tamarillo-base-en-v3", "`Tamarillo base-en` (v3, EN)", "395.8M", "2,048 (8K)"),
        ("yaya36095-xlmr", "`yaya36095/xlm-roberta-text-detector` (ML)", "278.1M", "512"),
        ("bibbbu-xlmr", "`bibbbu/multilingual-ai-human-detector_xlm-roberta-base` (ML)", "278.1M", "512"),
        ("desklib-v1.01", "`desklib/ai-text-detector-v1.01` (EN)", "434.0M", "768"),
    ]

    t1_rows, t2_rows, t3_rows, se_lang_rows = [], [], [], []
    for k, disp, pm, ctx in order:
        m = ev_models.get(k)
        if not m or "error" in m:
            continue
        s = m["suites"]
        se, pt = s["ext_semeval2024_ml"], s["ext_portuguese_ood"]
        t1_rows.append(
            f"| {disp} | {pm} | {ctx} "
            f"| {_fmt(se['roc_auc'])} / {_fmt(se['f1_050'])} / {_pct(se['fpr_050'])} "
            f"| {_fmt(pt['roc_auc'])} / {_fmt(pt['f1_050'])} / {_pct(pt['fpr_050'])} "
            f"| **{_fmt(m['ext_ml2_mean_auc'])} / {_fmt(m['ext_ml2_mean_f1'])}** |"
        )
        if "by_source" in se:
            bs = se["by_source"]
            se_lang_rows.append(
                f"| {disp} "
                f"| {_fmt(bs.get('semeval24_arabic', {}).get('roc_auc'))} / {_fmt(bs.get('semeval24_arabic', {}).get('f1_050'))} "
                f"| {_fmt(bs.get('semeval24_german', {}).get('roc_auc'))} / {_fmt(bs.get('semeval24_german', {}).get('f1_050'))} "
                f"| {_fmt(bs.get('semeval24_italian', {}).get('roc_auc'))} / {_fmt(bs.get('semeval24_italian', {}).get('f1_050'))} "
                f"| {_fmt(bs.get('semeval24_outfox', {}).get('roc_auc'))} / {_fmt(bs.get('semeval24_outfox', {}).get('f1_050'))} |"
            )
        p4 = s["diag_phi4_ml_10lang"]
        t2_rows.append(
            f"| {disp} | {pm} "
            f"| **{_fmt(p4['roc_auc'])} / {_fmt(p4['f1_050'])}** "
            f"| {_fmt(p4['clean_only']['roc_auc'])} / {_fmt(p4['clean_only']['f1_050'])} "
            f"| {_fmt(p4['humanized_only']['roc_auc'])} / {_fmt(p4['humanized_only']['f1_050'])} "
            f"| {_pct(p4['fpr_050'])} |"
        )
        esl = s.get("ood_esl_human", {})
        t3_rows.append(
            f"| {disp} | {pm} "
            f"| {_fmt(s['ood_raid_unseen_models']['roc_auc'])} "
            f"| {_fmt(s['ood_raid_unseen_domains']['roc_auc'])} "
            f"| {_fmt(s['ood_raid_unseen_attacks']['roc_auc'])} "
            f"| {_fmt(s['ood_dmitva']['roc_auc'])} "
            f"| {_fmt(s['ood_humanizer_2026']['roc_auc'])} "
            f"| **{_fmt(m.get('en_ood6_mean_auc'))}** "
            f"| {_pct(esl.get('fpr_050'))} |"
        )

    # Per-language Phi-4 10L breakdown for our model
    p4_me = su["diag_phi4_ml_10lang"]
    lang_rows = []
    for l in LANGS_10:
        ld = p4_me["by_lang"].get(l)
        if ld:
            lang_rows.append(f"| `{l}` | {ld['n']} | {_fmt(ld['roc_auc'])} | {_fmt(ld['f1_050'])} | {_pct(ld['fpr_050'])} |")

    onnx_rows = []
    for key, label in [
        ("fp32", "FP32 (`onnx/model.onnx`)"),
        ("fp16", "FP16 (`onnx/model_fp16.onnx`)"),
        ("int8", "Gather-INT8 (`onnx/model_quantized.onnx`)"),
    ]:
        a = arts.get(key)
        if not a or not a.get("passed_gate") or not (model_dir / _fn(a)).exists():
            continue
        ps, pl = a["parity_short"], a["parity_2048"]
        onnx_rows.append(
            f"| {label} | {a['size_mb']:.1f} MB | {ps['agreement']*100:.1f}% / `{ps['max_abs_prob_diff']:.5f}` "
            f"| {pl['agreement']*100:.1f}% / `{pl['max_abs_prob_diff']:.5f}` "
            f"| {a['cpu_latency_64']['p50_ms']:.2f} ms | {a['cpu_latency_512']['p50_ms']:.2f} ms "
            f"| {a['cpu_latency_1024']['p50_ms']:.2f} ms | {a['cpu_latency_2048']['p50_ms']:.2f} ms |"
        )

    short_n = fp32["parity_short"].get("n_probes", 16)
    long_n = fp32["parity_2048"].get("n_probes", 8)
    langs_yaml = "\n".join(f"  - {l}" for l in LANGS_10)

    repo_files = [
        ("README.md", "Model card, external multilingual & English OOD benchmarks, quickstarts & limitations"),
        ("config.json", "Model config (`ModernBertForSequenceClassification`, binary `{0: human, 1: ai_generated}`)"),
        ("model.safetensors", "PyTorch weights (`140.6M` params)"),
        ("tokenizer.json", "Fast multilingual tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("calibration.json", "Validation temperature scaling diagnostics"),
        ("training_summary.json", "Validation selection metrics & training metadata"),
        ("assets/pareto.svg", "2-panel Multilingual & Cross-Generator Pareto SVG chart"),
        ("eval_results.json", "Full 6-model Multilingual + English frozen evaluation JSON"),
        ("onnx_benchmark.json", "Short & 2,048-token ONNX parity + 4-thread CPU latency JSON"),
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
            repo_files.append((f"scripts/{sf.name}", "Reproducible training, synthesis, ONNX export & evaluation script"))
    repo_files_md = "\n".join(f"| `{p}` | {d} |" for p, d in repo_files)

    bvm = ts.get("best_val_metrics", {})
    val_auc = bvm.get("roc_auc", ts.get("best_val_auc", 0.0))
    val_f1 = bvm.get("macro_f1", bvm.get("f1", ts.get("best_val_f1", 0.0)))
    val_fpr = bvm.get("fpr_at_050", 0.0)
    tr_ex = int(ts.get("train_examples", 38227))
    va_ex = int(ts.get("val_examples", 2704))

    return f"""---
license: apache-2.0
language:
{langs_yaml}
base_model: jhu-clsp/mmBERT-small
pipeline_tag: text-classification
library_name: transformers
datasets:
  - Tamarillo/multilingual-ai-text-forensics-2026
  - Tamarillo/ai-text-forensics-2026
  - yaful/MAGE
  - liamdugan/raid
tags:
  - ai-text-detection
  - ai-text-detector
  - ai-content-detector
  - ai-content-detection
  - ai-generated-text
  - generated-text-detection
  - llm-detection
  - ai-detector
  - ai-detection
  - text-forensics
  - multilingual
  - humanizer-defense
  - long-context
  - modernbert
  - mmbert
  - onnx
  - transformers.js
  - ai-security
  - tamarillo
model-index:
  - name: Tamarillo/ai-text-forensics-guard-small
    results:
      - task:
          type: text-classification
          name: External Public Multilingual AI-Text Detection (Zero-Touch OOD)
        dataset:
          type: custom
          name: External Multilingual OOD Pair (SemEval-2024 Task 8 ML Test + Human_vs_AI_Portuguese, n=3,400)
        metrics:
          - type: roc_auc
            value: {me['ext_ml2_mean_auc']:.4f}
            name: External Multilingual 2-Suite OOD Mean ROC-AUC
          - type: f1
            value: {me['ext_ml2_mean_f1']:.4f}
            name: External Multilingual 2-Suite OOD Mean F1@0.50
      - task:
          type: text-classification
          name: Generator-Disjoint 10-Language 2026 AI-Text Forensics Diagnostic
        dataset:
          type: custom
          name: Phi-4-mini-instruct 10-Language Clean + Humanized OOD (n=1,487)
        metrics:
          - type: roc_auc
            value: {p4_me['roc_auc']:.4f}
            name: 10-Lang Phi-4-mini OOD ROC-AUC
          - type: f1
            value: {p4_me['f1_050']:.4f}
            name: 10-Lang Phi-4-mini OOD F1@0.50
      - task:
          type: text-classification
          name: External English OOD-6 AI-Text Forensics & ESL Human FPR
        dataset:
          type: custom
          name: English 6-Suite OOD Mean (RAID Unseen Models/Domains/Attacks/Long + dmitva + Phi-4 EN Humanizer)
        metrics:
          - type: roc_auc
            value: {me.get('en_ood6_mean_auc', 0.0):.4f}
            name: English OOD-6 Mean ROC-AUC
          - type: fpr
            value: {su['ood_esl_human']['fpr_050']:.4f}
            name: IELTS ESL Non-Native Human FPR@0.50 (lower is better)
---

# Tamarillo/ai-text-forensics-guard-small

**`140.6M`-parameter, Apache-2.0, 10-language (`en, de, es, fr, pt, ru, ar, hi, ja, zh`) AI-Generated Text & Adversarial Humanizer Detector** built on `jhu-clsp/mmBERT-small` (`2,048`-token trained / `8K` native RoPE, `attn_implementation="eager"`, zero `trust_remote_code`, `{onnx_cnt}/3` parity-verified ONNX). Binary drop-in (`id2label = {{0: "human", 1: "ai_generated"}}`) for multilingual content moderation, academic/editorial forensics, and AI agent telemetry.

- **Model Family:** [`Tamarillo/ai-text-forensics-guard-tiny-en`](https://huggingface.co/Tamarillo/ai-text-forensics-guard-tiny-en) (`32.0M`, EN v3, `8.65 ms` CPU) · [`Tamarillo/ai-text-forensics-guard-small-en`](https://huggingface.co/Tamarillo/ai-text-forensics-guard-small-en) (`149.6M`, EN v2) · [`Tamarillo/ai-text-forensics-guard-base-en`](https://huggingface.co/Tamarillo/ai-text-forensics-guard-base-en) (`395.8M`, EN v3)
- **Open Companion Datasets:** [`Tamarillo/multilingual-ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-ai-text-forensics-2026) (`CC-BY-SA-4.0`, 10 langs) · [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026) (`Apache-2.0`)
- **Python ONNX SDK:** `pip install "tamarillo-guardrails[onnx]"` ([PyPI](https://pypi.org/project/tamarillo-guardrails/) · [GitHub](https://github.com/duoi-bt/tamarillo-guardrails))
- **Live Browser Demo:** [`Tamarillo/ai-text-forensics-guard-demo`](https://huggingface.co/spaces/Tamarillo/ai-text-forensics-guard-demo)

![Tamarillo/ai-text-forensics-guard-small Pareto Frontier](assets/pareto.svg)

## Highlights

- **Strictly External Public Multilingual OOD (`SemEval-2024 Task 8 ML Test` + `Human_vs_AI_Portuguese`, `n=3,400`, zero-touch):** **`{me['ext_ml2_mean_auc']:.3f}` Mean ROC-AUC / `{me['ext_ml2_mean_f1']:.3f}` Mean F1@0.50** at `2.0×` smaller size and `4×` longer trained context than 512-token XLM-RoBERTa baselines.
- **Generator-Disjoint 10-Language 2026 Diagnostic (`Phi-4-mini-instruct` clean + 2nd-pass humanized, `n=1,487`):** **`{p4_me['roc_auc']:.3f}` ROC-AUC / `{p4_me['f1_050']:.3f}` F1@0.50** (`{_fmt(p4_me['clean_only']['roc_auc'])}` clean / `{_fmt(p4_me['humanized_only']['roc_auc'])}` humanized, `{_pct(p4_me['fpr_050'])}` human FPR).
- **Strong English OOD-6 & Low Non-Native ESL FPR:** **`{me.get('en_ood6_mean_auc', 0.0):.3f}` English OOD-6 Mean AUC** with **`{_pct(su['ood_esl_human']['fpr_050'])}` IELTS ESL Human FPR@0.50**.
- **`{onnx_cnt}/3` Parity-Verified ONNX Exports:** FP32 (`{fp32['size_mb']:.1f} MB`), FP16 (`{fp16['size_mb']:.1f} MB`), and Gather-INT8 (`{q8['size_mb']:.1f} MB` @ `{q8['cpu_latency_64']['p50_ms']:.1f} ms` CPU).

## Output Schema

| Index | Label | Description |
|---:|---|---|
| `0` | `human` | Human-written prose (multilingual web, news, academic, or ESL writing) |
| `1` | `ai_generated` | LLM-generated or 2nd-pass LLM-humanized/paraphrased text |

---

## 30-Second Quickstart

### PyTorch (`transformers`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

repo = "Tamarillo/ai-text-forensics-guard-small"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo, attn_implementation="eager").eval()

samples = [
    "Mein Fahrradreifen platzte gestern zwei Straßen vor dem Bahnhof, also musste ich im Regen den ganzen Berg hochschieben.",
    "Im heutigen sich rasch wandelnden digitalen Zeitalter spielt künstliche Intelligenz eine entscheidende Rolle bei der Transformation moderner Arbeitsabläufe.",
]
enc = tok(samples, padding=True, truncation=True, max_length=2048, return_token_type_ids=False, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1].tolist()

for txt, p in zip(samples, probs):
    print(f"p(ai_generated)={{p:.4f}} -> {{'AI' if p >= 0.5 else 'HUMAN'}} | {{txt[:60]}}")
# Expected: sample 1 -> HUMAN (p < 0.50); sample 2 -> AI (p >= 0.50)
```

### Zero-PyTorch ONNX Runtime (CPU / `tamarillo-guardrails`)

```bash
pip install "tamarillo-guardrails[onnx]"
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

LABELS = ["human", "ai_generated"]
repo = "Tamarillo/ai-text-forensics-guard-small"
tok = AutoTokenizer.from_pretrained(repo)
sess = ort.InferenceSession(hf_hub_download(repo, "{cpu_file}"), providers=["CPUExecutionProvider"])
enc = tok(["En la actualidad, la inteligencia artificial desempeña un papel fundamental en la optimización de procesos empresariales."], truncation=True, max_length=2048, return_token_type_ids=False, return_tensors="np")
logits = sess.run(["logits"], {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0][0]
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print({{LABELS[i]: round(float(v), 4) for i, v in enumerate(probs)}})
# Expected: {{'human': <low>, 'ai_generated': >0.50}}
```

### Browser / Edge WASM (Transformers.js)

> **Browser download note:** `small` (`{wasm_dtype}`) downloads **`{wasm_mb:.1f} MB`** on first load for 10-language coverage. For lightweight English-only browser tabs, prefer [`Tamarillo/ai-text-forensics-guard-tiny-en`](https://huggingface.co/Tamarillo/ai-text-forensics-guard-tiny-en) (`61.3 MB` FP16).

```bash
npm install @huggingface/transformers
```

```js
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const LABELS = ["human", "ai_generated"]; // matches config.json id2label {{0: "human", 1: "ai_generated"}}
const repo = "Tamarillo/ai-text-forensics-guard-small";
const tok = await AutoTokenizer.from_pretrained(repo);
const model = await AutoModelForSequenceClassification.from_pretrained(repo, {{ dtype: "{wasm_dtype}" }});

const enc = await tok("En la actualidad, la inteligencia artificial desempeña un papel fundamental.", {{
  truncation: true,
  max_length: 2048,
}});
const {{ logits }} = await model(enc);
const arr = Array.from(logits.data);
const m = Math.max(...arr);
const ex = arr.map((x) => Math.exp(x - m));
const probs = ex.map((x) => x / ex.reduce((a, b) => a + b, 0));
console.log(Object.fromEntries(LABELS.map((l, i) => [l, Number(probs[i].toFixed(4))])));
// Expected: {{ human: <low>, ai_generated: >0.50 }}
```

---

## Benchmarks (Unified 6-Model Frozen Evaluation)

All 6 models are evaluated on identical deterministic splits bundled in [`eval_results.json`](eval_results.json) at the fixed `0.50` probability threshold (raw logits — no test-set threshold tuning). Strictly external public benchmarks (Tables 1 & 3) and author-created generator-disjoint diagnostics (Table 2) are reported separately.

### 1. Strictly External Public Multilingual OOD Benchmarks (`n=3,400`)

Neither [`d0rj/SemEval2024-task8`](https://huggingface.co/datasets/d0rj/SemEval2024-task8) (`subtaskA_multilingual`, official `test` split: `n=2,400` balanced across Arabic, German, **strictly unseen Italian**, and Outfox English) nor [`Samambas/Human_vs_AI_Portuguese`](https://huggingface.co/datasets/Samambas/Human_vs_AI_Portuguese) (`n=1,000` balanced Portuguese from `Wikipedia-TucanoBR` vs unseen `dolphin-2.9`, `portuguese_llava`, `Gemini`, `ChatGPT`, `DeepSeek`) appeared in Tamarillo training or validation data.

| Model | Params | Context | SemEval-2024 ML Test (AUC / F1 / FPR ↓) | Portuguese OOD (AUC / F1 / FPR ↓) | **Ext. ML 2-Suite Mean (AUC / F1)** |
|---|---:|---|---:|---:|---:|
{chr(10).join(t1_rows)}

*Note on Portuguese F1@0.50 vs. FPR:* On `Human_vs_AI_Portuguese`, `Tamarillo small` achieves **`#1` ROC-AUC (`0.856`)** at only **`6.0%` human FPR** (`49.8%` TPR at default `0.50` threshold), whereas `yaya36095-xlmr` (`98.8%` human FPR), `bibbbu-xlmr` (`55.0%` FPR), and `desklib-v1.01` (`36.8%` FPR) achieve higher raw F1@0.50 (`0.663–0.731`) largely by flagging a large fraction of human Portuguese prose as AI. Applications prioritizing higher recall on Portuguese can tune the operating threshold using [`calibration.json`](calibration.json) (`thr_5fpr_val=0.238`).

#### Per-Language Breakdown on `SemEval-2024 Task 8 Multilingual Test` (`n=2,400`, AUC / F1@0.50)

Italian (`semeval24_italian`, `n=600`) is a **zero-shot unseen language** for `Tamarillo/ai-text-forensics-guard-small`.

| Model | Arabic (`n=600`) | German (`n=600`) | Italian *(unseen, `n=600`)* | Outfox EN (`n=600`) |
|---|---:|---:|---:|---:|
{chr(10).join(se_lang_rows)}

### 2. Author-Created 10-Language Generator-Disjoint 2026 Diagnostic (`Phi-4-mini-instruct`, `n=1,487`)

> **Diagnostic caveat:** Although generated strictly by unseen MIT `microsoft/Phi-4-mini-instruct` (clean + 2nd-pass multilingual humanized), this author-created split samples its human passages from the same upstream corpora (`allenai/c4` + `wikipedia`, disjoint rows) and shares our prompt taxonomy with training data — making it an easier in-distribution-human / cross-generator sanity check (`1.000` AUC) than the strictly external public OOD benchmarks in Tables 1 & 3.

| Model | Params | **All 10 Langs (AUC / F1)** | Clean AI Only (AUC / F1) | 2nd-Pass Humanized Only (AUC / F1) | Human FPR@0.50 ↓ |
|---|---:|---:|---:|---:|---:|
{chr(10).join(t2_rows)}

<details>
<summary>Per-Language Breakdown on 10-Lang Phi-4-mini OOD (Tamarillo small)</summary>

| Language | n | ROC-AUC | F1@0.50 | Human FPR@0.50 ↓ |
|---|---:|---:|---:|---:|
{chr(10).join(lang_rows)}

</details>

### 3. English OOD-6 & Non-Native ESL Human FPR Audit

Evaluated on our frozen English OOD-6 suites (`RAID` unseen models `gpt4 + mistral-chat`, unseen domains `recipes + poetry`, unseen attacks `number + perplexity_misspelling`, long docs, CC-BY-4.0 `dmitva`, and `Phi-4` EN humanizer) plus `chillies/ielts-writing-task2-essays` (non-native English human FPR audit).

| Model | Params | RAID Models | RAID Domains | RAID Attacks | dmitva | Phi-4 EN Hum. | **EN OOD-6 Mean AUC** | IELTS ESL FPR ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t3_rows)}

---

## ONNX Exports, Parity Gates & 4-Thread x86-64 CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`4` threads, `bs=1`, `p50` ms) with strict `>=0.995` binary decision agreement (`p >= 0.50`) on short (`n={short_n}`, `512` tok) and long (`n={long_n}`, `2,048` tok) probe sets ([`onnx_benchmark.json`](onnx_benchmark.json)).

| Artifact | Size | Short Parity (`n={short_n}`, Agree / Δmax) | 2,048-Tok Parity (`n={long_n}`, Agree / Δmax) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 1,024 tok | CPU @ 2,048 tok |
|---|---:|---|---|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

---

## Training Recipe & Data Provenance

- **Base Model:** `jhu-clsp/mmBERT-small` (`140.6M`, Apache-2.0, `2,048`-token training window, `8,192`-token native RoPE).
- **Loss & Regularization:** Asymmetric Low-FPR BCE (`fp_weight=1.60` on human `y=0` examples to curb false accusations on non-native/formal prose) + Paired Clean-vs-Humanized Symmetric KL Consistency (`lam_kl=0.30`) + GPU EMA (`decay=0.996`) + post-training temperature scaling ([`calibration.json`](calibration.json)), selected strictly on held-out validation (`train_examples={tr_ex:,}`, `val_examples={va_ex:,}`, `val_auc={float(val_auc):.4f}`, `val_macro_f1={float(val_f1):.4f}`, `val_fpr_050={float(val_fpr)*100:.2f}%`).
- **100% Commercially Permissive Data:** `Tamarillo/multilingual-ai-text-forensics-2026` (`CC-BY-SA-4.0`, 10 langs: `allenai/c4` ODC-BY + `wikimedia/wikipedia` CC-BY-SA-3.0 human vs. Apache-2.0 `Qwen3-8B`, `Mistral-7B-Instruct-v0.3`, `Qwen2.5-7B-Instruct`), `Tamarillo/ai-text-forensics-2026` (`Apache-2.0`), `yaful/MAGE` (`Apache-2.0`, train split), and `liamdugan/raid` (`MIT`, train split excluding held-out OOD models/domains/attacks).

## Limitations & Responsible Use

- **Never use as sole evidence for punitive action:** Automated AI-text detectors produce false positives on heavily edited, formulaic, or non-native human writing and false negatives on heavily human-edited or short (`<80` char) AI text. Always combine with provenance metadata or human review.
- **English-specialist vs. Multilingual trade-off:** On pure English-only traffic, our English-specialist siblings (`Tamarillo/ai-text-forensics-guard-tiny-en` v3 and `base-en` v3) or larger English-only baselines (`desklib-v1.01`, `tropa-mini`) may outperform `small` on specific English subdomains; `small` is designed for **10-language** deployments and low-latency CPU/edge multilingual forensics.
- **Untrained languages & adversarial drift:** Performance outside the 10 trained languages (though evaluated zero-shot on Italian inside SemEval-2024) and against future unseen decoding/watermark-stripping pipelines may degrade.
- **Why `attn_implementation="eager"`:** Prevents ModernBERT SDPA/FlashAttention numerical drift across PyTorch/GPU versions and guarantees exact parity with our exported ONNX graphs.

## Repository Files

| File | Description |
|---|---|
{repo_files_md}

## License

Weights, ONNX exports, and training/evaluation scripts are released under **Apache-2.0**.
"""


def _verify_stage(stage_dir: Path) -> None:
    readme = (stage_dir / "README.md").read_text(encoding="utf-8")
    svg_path = stage_dir / "assets" / "pareto.svg"
    assert svg_path.exists(), f"Missing {svg_path}"
    ET.fromstring(svg_path.read_text(encoding="utf-8"))

    m_yaml = re.match(r"^---\n(.*?)\n---", readme, re.S)
    assert m_yaml, "Missing YAML frontmatter"
    yaml_txt = m_yaml.group(1)
    for tag in sorted(REQUIRED_TAGS):
        assert f"  - {tag}" in yaml_txt, f"Missing required YAML tag '{tag}'"

    py_blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert py_blocks, "No Python code blocks"
    for blk in py_blocks:
        ast.parse(blk)

    no_code = re.sub(r"```.*?```", "", readme, flags=re.S)
    file_pat = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|sh|json|onnx|svg|md|safetensors))`")
    missing = [c for c in sorted(set(file_pat.findall(no_code))) if not (stage_dir / c).exists()]
    assert not missing, f"Dangling backticked paths in README.md: {missing}"
    print(f"[verify] PASS {stage_dir.name}: SVG OK, {len(REQUIRED_TAGS)} tags OK, {len(py_blocks)} Python blocks AST-OK, 0 dangling paths!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-job", type=str, required=True)
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--staging-dir", type=str, default="/workspace/release_staging/ai-text-forensics-guard-small")
    args = ap.parse_args()

    src_root = Path(f"/outputs/{args.train_job}")
    src_model = src_root / "model_small_multilingual"
    dst = Path(args.staging_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    for fn in (
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "calibration.json", "training_summary.json", "onnx_benchmark.json",
    ):
        sp = src_model / fn
        if sp.exists():
            shutil.copy2(sp, dst / fn)

    dst_onnx = dst / "onnx"
    dst_onnx.mkdir(parents=True, exist_ok=True)
    for p in (src_model / "onnx").iterdir():
        if p.is_file():
            shutil.copy2(p, dst_onnx / p.name)

    shutil.copy2(Path(args.eval_json), dst / "eval_results.json")

    sdir = dst / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)
    for sf in (
        "synth_multilingual_2026.py",
        "run_synth_multilingual.sh",
        "train_v2.py",
        "export_onnx_v2.py",
        "eval_multilingual_forensics.py",
        "run_train_multilingual_small.sh",
        "run_eval_ml_complete.sh",
    ):
        shutil.copy2(Path("/workspace/ai_text_forensics_guard") / sf, sdir / sf)

    ev = json.loads((dst / "eval_results.json").read_text(encoding="utf-8"))["models"]
    ox = json.loads((dst / "onnx_benchmark.json").read_text(encoding="utf-8"))
    ts = json.loads((dst / "training_summary.json").read_text(encoding="utf-8"))

    build_pareto_svg(ev, dst / "assets" / "pareto.svg")
    readme = build_readme(dst, ev, ox, ts)
    (dst / "README.md").write_text(readme, encoding="utf-8")
    _verify_stage(dst)
    print(f"[stage_ml] Staged {dst} cleanly ({len(readme):,} bytes README.md)!")


if __name__ == "__main__":
    main()
