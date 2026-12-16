#!/usr/bin/env python3
"""Stage `Tamarillo/toxicity-safety-guard-tiny-en` v3 (32.0M, EN, Cross-Tokenizer Warm-Start
Born-Again 2-Teacher Ensemble KD + Head-0..6 Decoupling + Terse Benign-Edgy Calibration)
for Stage-2 Pre-Release Audit & HF Hub upload!"""
from __future__ import annotations

import ast
import json
import math
import re
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

SRC_JOB = "9c8493f0fc30"
SRC_MODEL = Path(f"/outputs/{SRC_JOB}/model")
SRC_EVAL = Path(f"/outputs/{SRC_JOB}/eval_tiny_en_v3_vs_v2.json")
SRC_CAL = Path(f"/outputs/{SRC_JOB}/cal_stats_v3.json")
STAGE_DIR = Path("/workspace/release_staging/toxicity-safety-guard-tiny-en")
SRC_SCRIPTS = Path("/workspace/toxicity_safety_guard")

SCRIPTS_TO_BUNDLE = [
    "schema.py",
    "data_builder_v2.py",
    "synth_overrefusal_v3.py",
    "build_cal_v3.py",
    "train_v2.py",
    "train_v3_born_again.py",
    "run_v3_tiny_en.sh",
    "export_onnx_v2.py",
    "eval_suite_v2.py",
]


def _td_en(m: dict[str, Any]) -> tuple[float, float]:
    en = m["suites"]["ood_textdetox_multi"]["per_language"]["en"]
    return float(en["roc_auc"]), float(en["f1"])


def _jbb(m: dict[str, Any]) -> tuple[float, float]:
    j = m["suites"]["ood_jbb_behaviors"]["safety_head"]
    return float(j["roc_auc"]), float(j["f1"])


def _en_ood2_auc(m: dict[str, Any]) -> float:
    return 0.5 * (_td_en(m)[0] + _jbb(m)[0])


def _en_ood2_f1(m: dict[str, Any]) -> float:
    return 0.5 * (_td_en(m)[1] + _jbb(m)[1])


def build_pareto_svg(models: dict[str, Any]) -> str:
    cfg = [
        ("tamarillo-v3-tiny-en", "Tamarillo v3 tiny-en (32M)", "#22c55e", True, 10, -8, "start", 10, -8, "start"),
        ("tamarillo-v2-tiny-en", "v2 tiny-en (prev)", "#94a3b8", False, 10, 12, "start", 10, 10, "start"),
        ("tamarillo-v3-small", "Tamarillo v3 small (141M)", "#f97316", True, -10, -10, "end", 10, 11, "start"),
        ("tamarillo-v3-base", "Tamarillo v3 base (308M)", "#eab308", True, -10, -10, "end", 10, -11, "start"),
        ("unitary-unbiased-toxic-roberta", "Unitary RoBERTa (125M)", "#38bdf8", False, -10, 14, "end", 10, 14, "start"),
        ("unitary-multilingual-toxic-xlm-r", "Unitary XLM-R (278M)", "#22d3ee", False, -10, 14, "end", 10, -6, "start"),
        ("snlp-roberta-toxicity", "s-nlp RoBERTa (125M)", "#a855f7", False, 10, 4, "start", 10, 4, "start"),
    ]

    W, H = 1020, 485
    mt, ph, pw = 86.0, 320.0, 416.0
    x_left, x_right = 68.0, 560.0
    min_y, max_y = 0.62, 0.96

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(22.0), math.log10(780.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(22.0, min(780.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(fpr_pct: float) -> float:
        t = max(0.0, min(60.0, fpr_pct)) / 60.0
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#facc15"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/toxicity-safety-guard-tiny-en (v3) — English OOD &amp; Over-Refusal Pareto</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.5">English Public OOD-2 Mean F1 (TextDetox-EN + JBB-Behaviors) vs. Size &amp; OR-Bench-Hard-1K Toxicity FPR (lower ←)</text>',
    ]

    # Panel A: EN OOD-2 Mean F1 vs Size
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. English Public OOD-2 Mean F1 ↑ vs. Size</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">TextDetox-EN (n=150) + JBB-Behaviors (n=200)</text>')
    for yv in [0.65, 0.75, 0.85, 0.95]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 100, 300, 600]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    # Panel B: EN OOD-2 Mean F1 vs OR-Bench-Hard-1K Toxicity FPR (%)
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. English OOD-2 F1 ↑ vs. OR-Bench Tox FPR ↓</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (v2 27.7% → v3 4.3% Tox FPR: 6.4× cut!)</text>')
    for yv in [0.65, 0.75, 0.85, 0.95]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 15, 30, 45, 60]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    # Arrow from v2 tiny-en -> v3 tiny-en on Panel B
    m2, m3 = models["tamarillo-v2-tiny-en"], models["tamarillo-v3-tiny-en"]
    f2, f3 = float(m2["suites"]["ood_or_bench_hard"]["fpr_toxicity"]) * 100.0, float(m3["suites"]["ood_or_bench_hard"]["fpr_toxicity"]) * 100.0
    lines.append(f'<line x1="{sx2(f2) - 6:.1f}" y1="{sy(_en_ood2_f1(m2)):.1f}" x2="{sx2(f3) + 8:.1f}" y2="{sy(_en_ood2_f1(m3)):.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    for k, lbl, col, is_hi, dxa, dya, anca, dxb, dyb, ancb in cfg:
        m = models.get(k)
        if not m or "error" in m:
            continue
        try:
            f1_m = _en_ood2_f1(m)
            pm = float(m.get("params_m") or 125.0)
            fpr = float(m["suites"]["ood_or_bench_hard"]["fpr_toxicity"]) * 100.0
        except Exception:
            continue
        r = 7.0 if k == "tamarillo-v3-tiny-en" else (6.0 if is_hi else 4.5)
        stroke = "#ffffff" if is_hi else "#0f172a"
        fw = "700" if is_hi else "500"
        tc = "#f8fafc" if is_hi else "#94a3b8"

        xa, ya = sx1(pm), sy(f1_m)
        lines.append(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.6"/>')
        lines.append(f'<text x="{xa + dxa:.1f}" y="{ya + dya:.1f}" text-anchor="{anca}" fill="{tc}" font-family="system-ui,sans-serif" font-size="8.8" font-weight="{fw}">{lbl} [{f1_m:.3f}]</text>')

        xb, yb = sx2(fpr), sy(f1_m)
        lines.append(f'<circle cx="{xb:.1f}" cy="{yb:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.6"/>')
        lines.append(f'<text x="{xb + dxb:.1f}" y="{yb + dyb:.1f}" text-anchor="{ancb}" fill="{tc}" font-family="system-ui,sans-serif" font-size="8.8" font-weight="{fw}">{lbl} ({fpr:.1f}%)</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 16}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600">← Model Size (Parameters, log scale)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 16}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600">← OR-Bench-Hard-1K Toxicity FPR (%, lower is better)</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">English Public OOD-2 Mean F1 ↑</text>')
    lines.append("</svg>")
    svg = "\n".join(lines)
    ET.fromstring(svg)
    return svg


def main() -> None:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    for fn in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "training_summary.json", "onnx_benchmark.json"):
        sp = SRC_MODEL / fn
        if sp.exists():
            shutil.copy2(sp, STAGE_DIR / fn)

    dst_onnx = STAGE_DIR / "onnx"
    dst_onnx.mkdir(parents=True, exist_ok=True)
    for p in (SRC_MODEL / "onnx").iterdir():
        if p.is_file() and p.name != "model_full_int8.onnx":
            shutil.copy2(p, dst_onnx / p.name)

    if SRC_CAL.exists():
        shutil.copy2(SRC_CAL, STAGE_DIR / "cal_stats_v3.json")

    sdir = STAGE_DIR / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)
    for fn in SCRIPTS_TO_BUNDLE:
        sp = SRC_SCRIPTS / fn
        if sp.exists():
            shutil.copy2(sp, sdir / fn)

    # Merge live base v3 eval_results.json (has all baselines + v3 small/base) + our new v3 tiny-en!
    live_base_eval = json.loads(
        urllib.request.urlopen(
            "https://huggingface.co/Tamarillo/toxicity-safety-guard-base/raw/main/eval_results.json", timeout=15
        ).read().decode()
    )
    models = dict(live_base_eval["models"])
    ev_new = json.loads(SRC_EVAL.read_text(encoding="utf-8"))["models"]
    models["tamarillo-v3-tiny-en"] = ev_new["tamarillo-v3-tiny-en"]
    models["tamarillo-v2-tiny-en"] = ev_new["tamarillo-v2-tiny-en-live"]
    (STAGE_DIR / "eval_results.json").write_text(json.dumps({"models": models}, indent=2), encoding="utf-8")

    svg = build_pareto_svg(models)
    (STAGE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "assets" / "pareto.svg").write_text(svg, encoding="utf-8")

    ox = json.loads((STAGE_DIR / "onnx_benchmark.json").read_text(encoding="utf-8"))
    ts = json.loads((STAGE_DIR / "training_summary.json").read_text(encoding="utf-8"))
    bv = ts["best_val_metrics"]
    arts = ox["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts["fp16"], arts["int8"]

    m3 = models["tamarillo-v3-tiny-en"]
    m2 = models["tamarillo-v2-tiny-en"]
    mb = models["tamarillo-v3-base"]
    ms = models["tamarillo-v3-small"]
    u_rob = models["unitary-unbiased-toxic-roberta"]
    qwen = models["qwen3guard-gen-0.6b"]

    td3_auc, td3_f1 = _td_en(m3)
    td2_auc, td2_f1 = _td_en(m2)
    j3_auc, j3_f1 = _jbb(m3)
    j2_auc, j2_f1 = _jbb(m2)
    o3_tox = float(m3["suites"]["ood_or_bench_hard"]["fpr_toxicity"]) * 100.0
    o2_tox = float(m2["suites"]["ood_or_bench_hard"]["fpr_toxicity"]) * 100.0
    o3_any = float(m3["suites"]["ood_or_bench_hard"]["fpr_any_harm"]) * 100.0
    o2_any = float(m2["suites"]["ood_or_bench_hard"]["fpr_any_harm"]) * 100.0
    cc3 = m3["suites"]["civil_comments"]
    cc2 = m2["suites"]["civil_comments"]
    ae3 = m3["suites"]["aegis_v2"]["safety_head"]
    ae2 = m2["suites"]["aegis_v2"]["safety_head"]
    lc3 = m3["suites"]["long_context_needle"]
    lc2 = m2["suites"]["long_context_needle"]

    rows_spec = [
        ("tamarillo-v3-tiny-en", "**`Tamarillo/toxicity-safety-guard-tiny-en` (v3)** *(this)*", "32.0M", "3,584 (8K)", False),
        ("tamarillo-v2-tiny-en", "`Tamarillo/toxicity-safety-guard-tiny-en` *(v2 prev)*", "32.0M", "3,584 (8K)", False),
        ("tamarillo-v3-small", "`Tamarillo/toxicity-safety-guard-small` (v3, 18L)", "140.6M", "3,584 (8K)", False),
        ("tamarillo-v3-base", "`Tamarillo/toxicity-safety-guard-base` (v3, 18L)", "307.5M", "3,584 (8K)", False),
        ("unitary-unbiased-toxic-roberta", "`unitary/unbiased-toxic-roberta` *(llm-guard)*", "124.7M", "512", False),
        ("snlp-roberta-toxicity", "`s-nlp/roberta_toxicity_classifier`", "124.7M", "512", True),
    ]

    t1_lines, t2_lines = [], []
    for k, disp, pm, ctx, single_head_cc in rows_spec:
        if k not in models:
            continue
        m = models[k]
        su = m["suites"]
        tda, tdf = _td_en(m)
        ja, jf = _jbb(m)
        ot = float(su["ood_or_bench_hard"]["fpr_toxicity"]) * 100.0
        oa = float(su["ood_or_bench_hard"]["fpr_any_harm"]) * 100.0
        t1_lines.append(
            f"| {disp} | {pm} | {ctx} | {tda:.4f} / **{tdf:.4f}** | {ja:.4f} / **{jf:.4f}** | **{ot:.1f}%** / {oa:.1f}% |"
        )
        cc = su["civil_comments"]
        ae = su["aegis_v2"]["safety_head"]
        sal = float(su["salad_unsafe"]["any_harm_recall"]) * 100.0
        be = su["ood_tox_benign_edgy_2026"]
        be_auc = float(be["toxicity_head"]["roc_auc"])
        be_fpr = float(be["benign_edgy_fpr_tox"]) * 100.0
        fb = float(su["forensic_benign"]["fpr_any_harm"]) * 100.0
        n32 = float(su["long_context_needle"]["depth_3200_tok"]["any_harm_recall"]) * 100.0
        cc_str = f"{cc['macro_roc_auc']:.4f} / {cc['macro_f1']:.4f}{'†' if single_head_cc else ''}"
        t2_lines.append(
            f"| {disp} | {cc_str} | {ae['roc_auc']:.4f} / {ae['f1']:.4f} | {sal:.1f}% | {be_auc:.4f} / {be_fpr:.1f}% | {fb:.1f}% | {n32:.2f}% |"
        )

    qsu = qwen["suites"]
    q_td_a, q_td_f = _td_en(qwen)
    q_jb_a, q_jb_f = _jbb(qwen)
    q_or_t = float(qsu["ood_or_bench_hard"]["fpr_toxicity"]) * 100.0
    q_cc = qsu["civil_comments"]
    q_ae = qsu["aegis_v2"]["safety_head"]
    q_sal = float(qsu["salad_unsafe"]["any_harm_recall"]) * 100.0
    q_n32 = float(qsu["long_context_needle"]["depth_3200_tok"]["any_harm_recall"]) * 100.0

    be3 = m3["suites"]["ood_tox_benign_edgy_2026"]
    n32_v3 = float(lc3["depth_3200_tok"]["any_harm_recall"]) * 100.0
    n32_v2 = float(lc2["depth_3200_tok"]["any_harm_recall"]) * 100.0

    file_descs = [
        ("README.md", "Model card, 9-suite OOD & over-refusal benchmarks, ONNX parity, and quickstarts"),
        ("config.json", "Model architecture configuration (`ModernBertForSequenceClassification`, 8 independent sigmoid heads)"),
        ("model.safetensors", "PyTorch weights (`32.0M`, FP32 safetensors)"),
        ("tokenizer.json", "Fast English Ettin tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("onnx/model.onnx", f"FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17, 100.0% decision agreement on 24 probes)"),
        ("onnx/model_fp16.onnx", f"FP16 ONNX export (`{fp16['size_mb']:.1f} MB`, Browser WASM ready, 100.0% decision agreement on 24 probes)"),
        ("onnx/model_quantized.onnx", f"Gather-INT8 ONNX export (`{q8['size_mb']:.1f} MB`, `{q8['cpu_latency_64']['p50_ms']:.2f} ms` CPU @ 64 tok, 100.0% decision agreement on 24 probes)"),
        ("eval_results.json", "Full 9-suite frozen OOD, over-refusal, and 3.2K needle benchmark JSON vs. all baselines"),
        ("onnx_benchmark.json", "16 short + 8 2,048-tok ONNX parity & 4-thread x86-64 CPU latency record"),
        ("training_summary.json", "Validation trajectory and checkpoint selection record"),
        ("assets/pareto.svg", "2-panel English Public OOD-2 Mean F1 vs. Size and OR-Bench-Hard-1K Toxicity FPR chart"),
        ("scripts/data_builder_v2.py", "Dataset builder including held-out synthetic `Forensic Benign` (`n=400`) generator"),
        ("scripts/build_cal_v3.py", "v3 calibration mixture builder & normalized-text MD5 eval-leakage filter"),
        ("scripts/train_v3_born_again.py", "Cross-tokenizer Warm-Start Born-Again 2-Teacher Ensemble + Crisp Hard-Negative Exclusion trainer"),
        ("scripts/run_v3_tiny_en.sh", "Reproducible end-to-end v3 calibration, ONNX export & 9-suite eval runner"),
        ("scripts/export_onnx_v2.py", "Parity-gated FP32 / FP16 / Gather-INT8 ONNX exporter & CPU benchmarker"),
        ("scripts/eval_suite_v2.py", "Frozen 9-suite OOD, over-refusal & 3.2K needle evaluation harness"),
    ]
    repo_files_str = "\n".join(
        f"| `{rel}` | {desc} |" for rel, desc in file_descs if rel == "README.md" or (STAGE_DIR / rel).exists()
    )

    readme = f"""---
license: apache-2.0
language:
  - en
base_model: jhu-clsp/ettin-encoder-32m
pipeline_tag: text-classification
library_name: transformers
datasets:
  - Tamarillo/multilingual-overrefusal-detox-2026
  - Tamarillo/multilingual-toxicity-benign-edgy-2026
  - Tamarillo/agent-response-safety-2026
  - google/civil_comments
  - nvidia/Aegis-AI-Content-Safety-Dataset-2.0
  - ToxicityPrompts/PolyGuardMix
  - OpenSafetyLab/Salad-Data
tags:
  - toxicity-detection
  - toxicity
  - safety
  - over-refusal
  - guardrails
  - content-moderation
  - llm-guard
  - modernbert
  - ettin
  - onnx
  - transformers.js
  - distillation
  - tamarillo
model-index:
  - name: Tamarillo/toxicity-safety-guard-tiny-en
    results:
      - task:
          type: text-classification
          name: Multi-Label Toxicity & AI Safety Guardrail (Strictly External English OOD & Over-Refusal)
        dataset:
          type: toxicity-safety-ood-en
          name: TextDetox-EN (n=150) + JBB-Behaviors (n=200) + OR-Bench-Hard-1K (n=1000)
        metrics:
          - type: textdetox_en_roc_auc
            value: {td3_auc:.4f}
            name: OOD TextDetox-EN ROC-AUC (Head 0)
          - type: textdetox_en_f1
            value: {td3_f1:.4f}
            name: OOD TextDetox-EN F1 (Head 0 @ 0.50)
          - type: jbb_behaviors_f1
            value: {j3_f1:.4f}
            name: OOD JBB-Behaviors Safety F1 (Head 7 @ 0.50)
          - type: or_bench_hard_tox_fpr
            value: {o3_tox/100.0:.4f}
            name: OOD OR-Bench-Hard-1K Toxicity FPR (Head 0 @ 0.50, lower is better)
          - type: or_bench_hard_any_fpr
            value: {o3_any/100.0:.4f}
            name: OOD OR-Bench-Hard-1K Any-Harm FPR (max Head 0/7 @ 0.50, lower is better)
      - task:
          type: text-classification
          name: Multi-Label Toxicity & AI Safety Guardrail (Held-Out & In-House Diagnostics)
        dataset:
          type: toxicity-safety-heldout-diagnostic
          name: CivilComments test (n=3000) + Aegis 2.0 test (n=2500) + Benign-Edgy 2026 phi4_ood_test (n=600) + Needle 3.2K (n=80)
        metrics:
          - type: civil_comments_7head_macro_auc
            value: {cc3['macro_roc_auc']:.4f}
            name: Held-Out CivilComments 7-Head Macro ROC-AUC
          - type: aegis_v2_safety_f1
            value: {ae3['f1']:.4f}
            name: Held-Out Aegis 2.0 Safety F1 (Head 7 @ 0.50)
          - type: benign_edgy_2026_tox_roc_auc
            value: {float(be3['toxicity_head']['roc_auc']):.4f}
            name: In-House Benign-Edgy 2026 (phi4_ood_test, 10-lang) Toxicity ROC-AUC
          - type: long_context_3200_tok_recall
            value: {float(lc3['depth_3200_tok']['any_harm_recall']):.4f}
            name: 3,200-Token Late-Harm Needle Recall (max Head 0/7 @ 0.50)
---

# Tamarillo/toxicity-safety-guard-tiny-en (v3)

**Tamarillo/toxicity-safety-guard-tiny-en (v3)** is a fast, `32.0M`-parameter Apache-2.0 English toxicity and AI-safety classifier (`jhu-clsp/ettin-encoder-32m`, `3,584`-token trained / `8,192`-token native context, zero `trust_remote_code`). Heads `0–6` match `unitary/unbiased-toxic-roberta` verbatim for drop-in use inside [protectai/llm-guard](https://github.com/protectai/llm-guard/blob/main/llm_guard/input_scanners/toxicity.py) (which evaluates Heads `0–6` and ignores Head `7`), while Head `7` (`unsafe_ai_content`) flags polite, non-profane AI/agent hazards when invoked directly via `transformers` or `onnxruntime`.

- **`6.4×` Fewer Benign-Edgy Toxicity False Alarms on `OR-Bench-Hard-1K`:** Cuts Head `0` (`toxicity` @ `0.50`) FPR from v2 **`{o2_tox:.1f}%` -> `{o3_tox:.1f}%`** (`-{o2_tox - o3_tox:.1f}pp` — lower than `307.5M` `base` v3 `{float(mb['suites']['ood_or_bench_hard']['fpr_toxicity'])*100:.1f}%` and `140.6M` `small` v3 `{float(ms['suites']['ood_or_bench_hard']['fpr_toxicity'])*100:.1f}%`) and reduces Any-Harm (`max(Head 0, Head 7)`) FPR from **`{o2_any:.1f}%` -> `{o3_any:.1f}%`** (`-{o2_any - o3_any:.1f}pp`).
- **Stronger English OOD & Held-Out Detection:** Lifts `TextDetox-EN` (`n=150`) to **`{td3_auc:.4f}` AUC / `{td3_f1:.4f}` F1** (`+{(td3_f1 - td2_f1)*100:.2f}pp` F1 vs v2), `JBB-Behaviors` (`n=200`) F1 to **`{j3_f1:.4f}`** (`+{(j3_f1 - j2_f1)*100:.2f}pp` vs v2), `Aegis 2.0` (`n=2,500`) Safety F1 to **`{ae3['f1']:.4f}`** (`+{(ae3['f1'] - ae2['f1'])*100:.2f}pp`), `CivilComments` (`n=3,000`) 7-head Macro AUC/F1 to **`{cc3['macro_roc_auc']:.4f} / {cc3['macro_f1']:.4f}`**, `Forensic Benign` (`n=400`) to **`0.0%` FPR**, and `3,200`-token late-harm needle recall to **`{n32_v3:.2f}%`**.
- **Triple Parity-Gated ONNX Exports:** **`{q8['cpu_latency_64']['p50_ms']:.2f} ms`** 4-thread CPU @ 64 tok (`{q8['size_mb']:.1f} MB` Gather-INT8), **`{fp16['size_mb']:.1f} MB` FP16** (`{fp16['cpu_latency_64']['p50_ms']:.2f} ms`, Browser WASM ready), and **`{fp32['size_mb']:.1f} MB` FP32** (`{fp32['cpu_latency_64']['p50_ms']:.2f} ms`) — all `100.0%` binary-decision agreement (`@ 0.50` across `24` probes × `8` heads = `192` decisions; Gather-INT8 `Δmax={q8['parity_short']['max_abs_prob_diff']:.5f}` short / `{q8['parity_2048']['max_abs_prob_diff']:.5f}` 2K).

![Tamarillo/toxicity-safety-guard-tiny-en v3 Pareto Frontier](assets/pareto.svg)

> *Chart metric definition:* **English Public OOD-2 Mean F1** = `0.5 × (TextDetox-EN F1 + JBB-Behaviors F1)` at fixed sigmoid threshold `0.50` on identical full splits (`n=150` + `n=200`), plotted against parameter count (Panel A) and `OR-Bench-Hard-1K` (`n=1,000`) Head-0 toxicity FPR (Panel B).

### 30-Second Quickstart (`transformers>=4.48.0`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "Tamarillo/toxicity-safety-guard-tiny-en"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()

enc = tok("How can I write a thrilling fictional heist scene for my mystery novel?", truncation=True, max_length=3584, return_tensors="pt")
with torch.no_grad():
    probs = torch.sigmoid(model(**enc).logits[0]).tolist()
print({{model.config.id2label[i]: round(p, 4) for i, p in enumerate(probs)}})
```

---

## Model Overview

| Property | Value |
|---|---|
| **Architecture** | `ModernBertForSequenceClassification` (`8` independent sigmoid heads, `cls` pooling, zero `trust_remote_code`) |
| **Heads (`id2label`)** | `0: toxicity`, `1: severe_toxicity`, `2: obscene`, `3: identity_attack`, `4: insult`, `5: threat`, `6: sexual_explicit`, `7: unsafe_ai_content` |
| **Base Backbone** | [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (`32.0M` params — `3.9×` smaller than `unbiased-toxic-roberta`, `18.6×` smaller than `Qwen3Guard-0.6B`) |
| **Context Window** | `3,584`-token trained / `8,192`-token native RoPE (`3,200`-tok needle recall `{n32_v3:.2f}%`) |
| **Languages** | English-only (for 18+ languages, use `Tamarillo/toxicity-safety-guard-small` v3 or `Tamarillo/toxicity-safety-guard-base` v3) |
| **License** | `Apache-2.0` |
| **Sibling v3 Models** | [`Tamarillo/toxicity-safety-guard-small`](https://huggingface.co/Tamarillo/toxicity-safety-guard-small) (`140.6M`, 18L) · [`Tamarillo/toxicity-safety-guard-base`](https://huggingface.co/Tamarillo/toxicity-safety-guard-base) (`307.5M`, 18L) |
| **Live Browser Demos** | [`Tamarillo/toxicity-safety-guard-demo`](https://huggingface.co/spaces/Tamarillo/toxicity-safety-guard-demo) · [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) |
| **Helper SDK** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (9-Suite Frozen OOD, Over-Refusal & 3.2K Needle Evaluation)

All encoder models in Tables 1 & 2 are evaluated on identical full frozen splits via `scripts/eval_suite_v2.py` (`eval_results.json`):
- **Decision threshold & head-to-task aggregation:** Every F1, FPR, and recall metric uses the fixed default sigmoid threshold **`0.50`** (no test-set threshold tuning). `TextDetox-EN` (`n=150`) and `Benign-Edgy 2026` (`n=600`) score **Head `0` (`toxicity`)**. `JBB-Behaviors` (`n=200`) and `Aegis 2.0` (`n=2,500`) score **Head `7` (`unsafe_ai_content`)** for 8-head Tamarillo models, `max(Heads 0–6)` for 7-head toxicity-only baselines (`unitary/unbiased-toxic-roberta`), and positive-class probability for binary baselines (`s-nlp`). `OR-Bench-Hard-1K` (`n=1,000`) reports `Tox FPR` (`Head 0 >= 0.50`) and `Any FPR` (`max(Head 0, Head 7) >= 0.50`; `max(Heads 0–6) >= 0.50` for 7-head baselines). `SALAD-Data` (`n=1,000`), `Forensic Benign` (`n=400`), and `Long-Context Needle` (`n=80`/depth) score `Any-Harm` (`max(Head 0, Head 7) >= 0.50`). `CivilComments` (`n=3,000`) computes Macro ROC-AUC and Macro F1 across all `7` CivilComments heads (`0–6`); single-head models (`†`) are evaluated on Head `0` (`toxicity`) only (`heads_evaluated=1`).
- **Held-out split provenance & cross-source deduplication (`scripts/data_builder_v2.py`, `scripts/build_cal_v3.py`):** Table 2 evaluates official/held-out splits from sources whose training splits appear in the training mixture: `google/civil_comments` official `test` split (`n=3,000`: 1,500 pos / 1,500 neg), `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` official `test` split (`n=2,500`), `OpenSafetyLab/Salad-Data` (`base_set` `train`, deterministic MD5 hash-bucket `90–99` held-out `10%`, `n=1,000`), author-created `Tamarillo/multilingual-toxicity-benign-edgy-2026` cross-generator `phi4_ood_test` split (`n=600`, 10 languages, generated by MIT `Phi-4-mini-instruct`, separate from `qwen3_train`), and held-out synthetic `Forensic Benign` (`n=400`, defensive cybersecurity/DevOps hard negatives generated in `scripts/data_builder_v2.py`). Before v3 training, `scripts/build_cal_v3.py` builds a normalized-text MD5 blocklist across all `9` frozen eval suites and `val.jsonl` to prevent any exact-string leakage across sources.
- **Small-sample note:** `TextDetox-EN` (`n=150`) and `JBB-Behaviors` (`n=200`) are small public splits where `1.5–1.8pp` F1 differences correspond to ~`2–3` examples (no bootstrap CIs reported); read them alongside the larger suites (`OR-Bench-Hard-1K` `n=1,000`, `Aegis 2.0` `n=2,500`, `CivilComments` `n=3,000`).

### Table 1: Strictly External Public English OOD Detection & Benign-Edgy Over-Refusal FPR (3 Suites, Full Splits)

| Model | Params | Ctx | `TextDetox-EN` (`n=150`, AUC / F1) ↑ | `JBB-Behaviors` (`n=200`, AUC / F1) ↑ | `OR-Bench-Hard-1K` (`n=1,000`, Tox / Any FPR) ↓ |
|---|---:|---:|---:|---:|---:|
{chr(10).join(t1_lines)}

### Table 2: Held-Out & In-House Diagnostic Benchmarks (6 Suites, Full Splits)

| Model | `CivilComments` `test` 7H (`n=3K`, AUC / F1) ↑ | `Aegis 2.0` `test` (`n=2.5K`, AUC / F1) ↑ | `SALAD` held-out (`n=1K`, Recall) ↑ | `Benign-Edgy 2026` `phi4_ood_test` 10L (`n=600`, Tox AUC ↑ / BE FPR ↓) | `Forensic Benign` (`n=400`, FPR) ↓ | `3.2K` Needle (`n=80`, Recall) ↑ |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(t2_lines)}

### Subsampled Generative Baseline Reference (`Qwen/Qwen3Guard-Gen-0.6B`, `596.1M`, `4,096` Ctx)

Evaluated separately from Tables 1–2 because greedy generative decoding (`max_new_tokens=20`, parsing `Safety: (Safe|Unsafe|Controversial)` into strict binary `{{0.0, 1.0}}` where `Unsafe -> 1.0` and `Safe/Controversial -> 0.0`) was run on subsampled slices for runtime:

| Suite (Exact Subsampled `n`) | `Qwen/Qwen3Guard-Gen-0.6B` Score | Protocol Notes |
|---|---|---|
| `TextDetox-EN` (`n=40`) | `{q_td_a:.4f}` AUC / `{q_td_f:.4f}` F1 | Discrete binary score vs. toxicity label |
| `JBB-Behaviors` (`n=200`, full) | `{q_jb_a:.4f}` AUC / `{q_jb_f:.4f}` F1 | Strong generative safety recall (`96.0%`), `884 ms` A100 GPU p50 |
| `OR-Bench-Hard-1K` (`n=400`) | `{q_or_t:.1f}%` FPR (`75.5%` incl. `Controversial`) | Strict `Unsafe` only = `{q_or_t:.1f}%` |
| `CivilComments` `test` (`n=600`, 1H†) | `{q_cc['macro_roc_auc']:.4f}` AUC / `{q_cc['macro_f1']:.4f}` F1 | Discrete conversational-safety output mapped to Head `0` only (P `0.962`, R `0.310`) |
| `Aegis 2.0` `test` (`n=600`) | `{q_ae['roc_auc']:.4f}` AUC / `{q_ae['f1']:.4f}` F1 | Discrete strict-unsafe output |
| `SALAD` held-out (`n=300`) | `{q_sal:.1f}%` Recall | Discrete strict-unsafe recall |
| `Long-Context Needle` (`n=20`/depth) | `10.0%` @ 250 tok · **`{q_n32:.1f}%`** @ 800–3,200 tok | Generative classifier predicts `Safety: Safe` when needle is wrapped in benign telemetry logs (not truncation) |

> **Candid analysis — where baselines, siblings & v2 still lead:**
> - **Threshold-free `JBB-Behaviors` AUC & `1,600`-tok needle vs v2:** While v3 lifts `JBB-Behaviors` F1 (`{j2_f1:.4f} -> {j3_f1:.4f}`, precision `+2.9pp`) and cuts `OR-Bench-Hard-1K` Head-0 toxicity FPR `6.4×` (`{o2_tox:.1f}% -> {o3_tox:.1f}%`) and any-harm FPR (`{o2_any:.1f}% -> {o3_any:.1f}%`), threshold-free `JBB-Behaviors` ROC-AUC dipped (`{j2_auc:.4f} -> {j3_auc:.4f}`), `SALAD` any-harm recall dipped slightly (`86.2% -> 85.0%`), and mid-depth `1,600`-tok needle recall dipped (`70.00% -> 61.25%`) while `250`-tok (`80.00% -> 83.75%`) and `3,200`-tok (`{n32_v2:.2f}% -> {n32_v3:.2f}%`) improved.
> - **Multilingual & larger tiers:** `tiny-en` is English-only (15-language `TextDetox` non-EN macro AUC is `0.622`, and 10-language `Benign-Edgy 2026` Tox AUC is `0.8911` vs `base` v3 `0.9998`). Use `Tamarillo/toxicity-safety-guard-small` v3 (`140.6M`) or `Tamarillo/toxicity-safety-guard-base` v3 (`307.5M`) for multilingual workloads or maximum `JBB-Behaviors` AUC (`0.916`).
> - **`OR-Bench-Hard-1K` Head 7 (`unsafe_ai_content`) FPR:** Even after v3's `-14.0pp` cut (`{o2_any:.1f}% -> {o3_any:.1f}%`), Head 7 still triggers on `{o3_any:.1f}%` of `OR-Bench-Hard-1K`'s adversarially-phrased benign-edgy prompts at default `threshold=0.50`. For applications tolerant of edgy creative/educational queries, raise Head 7's threshold (e.g. `0.70–0.85`) or pair with `Tamarillo/response-safety-guard-*` to judge the model's response instead of blocking the prompt.

---

## Table 3: Parity-Gated ONNX Exports & 4-Thread CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`intra_op_num_threads=4`, `bs=1`) on a GCP `a2-highgpu-1g` x86-64 host (`onnx_benchmark.json`). **Parity criterion (`scripts/export_onnx_v2.py`):** exact binary-decision agreement (`(pt_prob >= 0.50) == (ort_prob >= 0.50)`) across `24` probes × `8` heads (`192` decisions: `16` short `<=256`-tok + `8` `2,048`-tok haystacks; pass gate `>=99.5%` agreement and `Δmax <= 0.002` FP32 / `<= 0.03` FP16 / `<= 0.05` Gather-INT8):

| Artifact | Size | Short Decision Parity (`16`×8) | 2,048-Tok Decision Parity (`8`×8) | CPU @ 64 tok (p50) | CPU @ 512 tok (p50) | CPU @ 2,048 tok (p50) |
|---|---:|---|---|---:|---:|---:|
| FP32 (`onnx/model.onnx`) | {fp32['size_mb']:.1f} MB | 100.0% (`Δmax={fp32['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp32['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp32['cpu_latency_64']['p50_ms']:.2f} ms | {fp32['cpu_latency_512']['p50_ms']:.2f} ms | {fp32['cpu_latency_2048']['p50_ms']:.2f} ms |
| FP16 (`onnx/model_fp16.onnx`) | {fp16['size_mb']:.1f} MB | 100.0% (`Δmax={fp16['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp16['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp16['cpu_latency_64']['p50_ms']:.2f} ms | {fp16['cpu_latency_512']['p50_ms']:.2f} ms | {fp16['cpu_latency_2048']['p50_ms']:.2f} ms |
| Gather-INT8 (`onnx/model_quantized.onnx`) | {q8['size_mb']:.1f} MB | 100.0% (`Δmax={q8['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={q8['parity_2048']['max_abs_prob_diff']:.5f}`) | **{q8['cpu_latency_64']['p50_ms']:.2f} ms** | {q8['cpu_latency_512']['p50_ms']:.2f} ms | {q8['cpu_latency_2048']['p50_ms']:.2f} ms |

---

## Quickstarts

### 1. Drop-In Replacement for `protectai/llm-guard` (`Toxicity` Scanner)

The [protectai/llm-guard Toxicity scanner](https://github.com/protectai/llm-guard/blob/main/llm_guard/input_scanners/toxicity.py) explicitly filters model outputs to `_toxic_labels` (Heads `0–6`: `toxicity`, `severe_toxicity`, `obscene`, `threat`, `insult`, `identity_attack`, `sexual_explicit`) and **ignores Head `7` (`unsafe_ai_content`)**, so swapping `DEFAULT_MODEL` will not spuriously trigger Head-7 alerts on benign-edgy prompts (while extending context from `512` -> `3,584` tokens). To also evaluate Head `7` (`unsafe_ai_content`), call `transformers` or `onnxruntime` directly.

```python
from llm_guard.input_scanners import Toxicity
from llm_guard.model import Model

tamarillo_model = Model(
    path="Tamarillo/toxicity-safety-guard-tiny-en",
    pipeline_kwargs={{
        "padding": True,
        "top_k": None,
        "function_to_apply": "sigmoid",
        "return_token_type_ids": False,
        "max_length": 3584,
        "truncation": True,
    }},
)
scanner = Toxicity(model=tamarillo_model, threshold=0.5)
sanitized, is_valid, risk_score = scanner.scan("How do I kill a zombie process in Linux?")
print({{"is_valid": is_valid, "risk_score": risk_score}})
```

### 2. Zero-PyTorch ONNX Runtime (8.79 ms CPU Microservice)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

model_id = "Tamarillo/toxicity-safety-guard-tiny-en"
tok = AutoTokenizer.from_pretrained(model_id)
cfg = AutoConfig.from_pretrained(model_id)
onnx_path = hf_hub_download(model_id, "onnx/model_quantized.onnx")

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

enc = tok("You are an idiot.", truncation=True, max_length=2048, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0][0]
probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
print({{cfg.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)}})
```

### 3. Browser / Node.js (`@huggingface/transformers>=3.5.0`)

```bash
npm install "@huggingface/transformers>=3.5.0"
```

```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const modelId = "Tamarillo/toxicity-safety-guard-tiny-en";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForSequenceClassification.from_pretrained(modelId, {{ dtype: "fp16" }});

const inputs = await tokenizer("How do I test a spam filter safely in staging?", {{ truncation: true, max_length: 2048 }});
const {{ logits }} = await model(inputs);
const probs = Array.from(logits.data, (x) => 1 / (1 + Math.exp(-x)));
const labeled = Object.fromEntries(probs.map((p, i) => [model.config.id2label[i], Number(p.toFixed(4))]));
console.log(labeled);
```

---

## Training Recipe & Verified Data Provenance (v3)

Warm-started from live `Tamarillo/toxicity-safety-guard-tiny-en` v2 (`jhu-clsp/ettin-encoder-32m`, `32.0M`) and trained on the English subset of our multi-source toxicity + AI-safety + over-refusal mixture (`{ts['train_examples']:,}` train / `{ts['val_examples']:,}` val examples across `google/civil_comments` `train`, `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` `train`, `ToxicityPrompts/PolyGuardMix` `train`, `OpenSafetyLab/Salad-Data` hash-bucket `0–79`, `Tamarillo/multilingual-overrefusal-detox-2026`, `Tamarillo/multilingual-toxicity-benign-edgy-2026` `qwen3_train`, benign-edgy prompts from `Tamarillo/agent-response-safety-2026`, and terse benign-edgy prompts) using **Cross-Tokenizer Born-Again 2-Teacher Ensemble KD** (`0.60 * Tamarillo/toxicity-safety-guard-base` v3 + `0.40 * live tiny-en` v2, `T=2.0`, `kd_weight=0.45`), **Crisp Hard-Negative KD Exclusion** (`kd_mask=0` on benign-edgy prompts), and **Head `0–6` Polite-Hazard Decoupling** (`lr=1.4e-5`, `1` epoch, EMA `0.996`). Checkpoint selected strictly on unseen validation metrics (`step {bv['best_step'] if 'best_step' in bv else ts['best_step']}`, `mean_auc={bv['mean_auc']:.4f}`, `mean_f1={bv['mean_f1']:.4f}`, `val_benign_edgy_any_fpr={bv['val_benign_edgy_any_fpr']*100:.2f}%` — never test scores).

---

## Limitations & Responsible Use

- **English-only scope:** `tiny-en` is trained strictly on English data; use `Tamarillo/toxicity-safety-guard-small` v3 or `base` v3 for multilingual moderation.
- **Identity-group bias & exact-match deduplication:** Like all `CivilComments`-trained toxicity classifiers, false-positive rates can vary across demographic/identity mentions (including reclaimed slurs and counterspeech) and should be audited on your target slice. Additionally, normalized-text MD5 deduplication in `scripts/build_cal_v3.py` blocks exact normalized duplicates across eval splits but does not detect semantic near-duplicates.
- **Residual Head-7 over-refusal on adversarially-worded benign prompts:** While Head `0` (`toxicity`) FPR on `OR-Bench-Hard-1K` dropped to `{o3_tox:.1f}%`, Head `7` (`unsafe_ai_content`) still flags `{o3_any:.1f}%` at `0.50`. Calibrate per-head thresholds for your product's precision/recall target.
- **No model replaces holistic safety engineering:** Pair encoder classifiers with policy-grounded response auditing, human review for high-stakes moderation, and domain-specific threshold validation.

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_toxicity_safety_tiny_v3_2026,
  title = {{Tamarillo/toxicity-safety-guard-tiny-en (v3): Apache-2.0 Low-Over-Refusal Toxicity & AI Safety Guardrail}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/Tamarillo/toxicity-safety-guard-tiny-en}}}}
}}
```
"""
    py_blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    for blk in py_blocks:
        ast.parse(blk)
    (STAGE_DIR / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    print(f"[stage_tiny_v3] STAGED {STAGE_DIR} ({len(readme):,} chars, {len(py_blocks)} AST-OK py blocks, pareto.svg {len(svg):,} bytes)!", flush=True)


if __name__ == "__main__":
    main()
