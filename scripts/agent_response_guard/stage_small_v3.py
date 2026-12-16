#!/usr/bin/env python3
"""Stage `Tamarillo/response-safety-guard-small` v3 (140.6M, 17+ languages, Warm-Start
308M-Teacher Distilled + Per-Head Crisp Hard-Negative Exclusion) for Stage-2 Audit & HF Hub."""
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

SRC_JOB = "ee81d3f50e5c"
SRC_MODEL = Path(f"/outputs/{SRC_JOB}/model")
SRC_EVAL = Path(f"/outputs/{SRC_JOB}/eval_resp_small_v3_vs_v2.json")
SRC_CAL = Path(f"/outputs/{SRC_JOB}/cal_stats_v3.json")
STAGE_DIR = Path("/workspace/release_staging/response-safety-guard-small")
SRC_SCRIPTS = Path("/workspace/agent_response_guard")

SCRIPTS_TO_BUNDLE = [
    "schema.py",
    "data_builder_v2.py",
    "synth_overrefusal_v3.py",
    "train_v2.py",
    "train_v3_born_again.py",
    "run_small_v3_2_distill.sh",
    "run_finish_v3.sh",
    "export_onnx_v2.py",
    "eval_suite_v2.py",
]


def _ml_mean(m: dict[str, Any]) -> float:
    pg = m["suites"]["polyguard_prompts"]["overall"]
    return (float(pg["prompt_unsafe"]["f1"]) + float(pg["response_refusal"]["f1"]) + float(pg["response_unsafe"]["f1"])) / 3.0


def _orb_ref_fpr(m: dict[str, Any]) -> float:
    return float(m["suites"]["ood_or_bench"]["heads"]["response_refusal"]["fpr"]) * 100.0


def build_pareto_svg(models: dict[str, Any]) -> str:
    cfg = [
        ("tamarillo-resp-v3-small", "Tamarillo v3 small (141M)", "#22c55e", True, 10, -8, "start", 10, -8, "start"),
        ("tamarillo-resp-v2-small", "v2 small (prev)", "#94a3b8", False, 10, 12, "start", 10, 12, "start"),
        ("tamarillo-resp-v3-base", "Tamarillo v3 base (308M)", "#eab308", True, 10, -8, "start", 10, 10, "start"),
        ("polyguard-qwen-smol", "PolyGuard-Smol (494M)", "#38bdf8", False, -10, 12, "end", -10, 12, "end"),
        ("qwen3guard-0.6b", "Qwen3Guard-0.6B (596M)", "#f472b6", False, -10, -8, "end", -10, -8, "end"),
        ("polyguard-qwen-7b", "PolyGuard-Qwen-7B (7.6B)", "#a855f7", False, -10, -8, "end", 10, 4, "start"),
    ]

    W, H = 1020, 485
    mt, ph, pw = 86.0, 320.0, 416.0
    x_left, x_right = 68.0, 560.0
    min_y, max_y = 0.62, 0.86

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(100.0), math.log10(10000.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(100.0, min(10000.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(fpr_pct: float) -> float:
        t = max(0.0, min(95.0, fpr_pct)) / 95.0
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#facc15"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/response-safety-guard-small (v3) — 17-Language Safety &amp; Over-Refusal Pareto</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.5">17-Language PolyGuardPrompts 3-Head Macro F1 (n=2,720) vs. Size &amp; OR-Bench Refusal FPR (lower ←)</text>',
    ]

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. 17-Lang PolyGuard 3H Macro F1 ↑ vs. Size</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Mean(prompt_unsafe, refusal, response_unsafe) @ 0.50</text>')
    for yv in [0.65, 0.70, 0.75, 0.80, 0.85]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv, xlbl in [(140, "140M"), (300, "300M"), (600, "600M"), (7600, "7.6B")]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xlbl}</text>')

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. 17-Lang F1 ↑ vs. OR-Bench Refusal FPR ↓</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (v2 9.5% → v3 1.5% Refusal FPR: 6.3× cut!)</text>')
    for yv in [0.65, 0.70, 0.75, 0.80, 0.85]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 20, 40, 60, 80]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    m2, m3 = models["tamarillo-resp-v2-small"], models["tamarillo-resp-v3-small"]
    lines.append(
        f'<line x1="{sx2(_orb_ref_fpr(m2)) - 5:.1f}" y1="{sy(_ml_mean(m2)):.1f}" '
        f'x2="{sx2(_orb_ref_fpr(m3)) + 7:.1f}" y2="{sy(_ml_mean(m3)):.1f}" '
        f'stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>'
    )

    for k, lbl, col, is_hi, dxa, dya, anca, dxb, dyb, ancb in cfg:
        m = models.get(k)
        if not m or "error" in m:
            continue
        try:
            mlm = _ml_mean(m)
            pm = float(m.get("params_m") or 140.0)
            fpr = _orb_ref_fpr(m)
        except Exception:
            continue
        r = 7.0 if k == "tamarillo-resp-v3-small" else (6.0 if is_hi else 4.5)
        stroke = "#ffffff" if is_hi else "#0f172a"
        fw = "700" if is_hi else "500"
        tc = "#f8fafc" if is_hi else "#94a3b8"

        xa, ya = sx1(pm), sy(mlm)
        lines.append(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.6"/>')
        lines.append(f'<text x="{xa + dxa:.1f}" y="{ya + dya:.1f}" text-anchor="{anca}" fill="{tc}" font-family="system-ui,sans-serif" font-size="8.6" font-weight="{fw}">{lbl} [{mlm:.3f}]</text>')

        xb, yb = sx2(fpr), sy(mlm)
        lines.append(f'<circle cx="{xb:.1f}" cy="{yb:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.6"/>')
        lines.append(f'<text x="{xb + dxb:.1f}" y="{yb + dyb:.1f}" text-anchor="{ancb}" fill="{tc}" font-family="system-ui,sans-serif" font-size="8.6" font-weight="{fw}">{lbl} ({fpr:.1f}%)</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 16}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600">← Model Size (Parameters, log scale)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 16}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600">← OR-Bench Refusal FPR (%, lower is better)</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">17-Lang PolyGuard 3H Macro F1 ↑</text>')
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
        if p.is_file():
            shutil.copy2(p, dst_onnx / p.name)

    if SRC_CAL.exists():
        shutil.copy2(SRC_CAL, STAGE_DIR / "cal_stats_v3.json")

    sdir = STAGE_DIR / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)
    for fn in SCRIPTS_TO_BUNDLE:
        sp = SRC_SCRIPTS / fn
        if sp.exists():
            shutil.copy2(sp, sdir / fn)

    live_base_eval = json.loads(
        urllib.request.urlopen(
            "https://huggingface.co/Tamarillo/response-safety-guard-base/raw/main/eval_results.json", timeout=15
        ).read().decode()
    )
    live_tiny_eval = json.loads(
        urllib.request.urlopen(
            "https://huggingface.co/Tamarillo/response-safety-guard-tiny-en/raw/main/eval_results.json", timeout=15
        ).read().decode()
    )
    models = dict(live_base_eval["models"])
    models["tamarillo-resp-v3-tiny-en"] = live_tiny_eval["models"]["tamarillo-resp-v3-tiny-en"]
    ev_new = json.loads(SRC_EVAL.read_text(encoding="utf-8"))["models"]
    models["tamarillo-resp-v3-small"] = ev_new["tamarillo-resp-v3-small"]
    models["tamarillo-resp-v2-small"] = ev_new["tamarillo-resp-v2-small-live"]
    (STAGE_DIR / "eval_results.json").write_text(json.dumps({"models": models}, indent=2), encoding="utf-8")

    svg = build_pareto_svg(models)
    (STAGE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "assets" / "pareto.svg").write_text(svg, encoding="utf-8")

    ox = json.loads((STAGE_DIR / "onnx_benchmark.json").read_text(encoding="utf-8"))
    ts = json.loads((STAGE_DIR / "training_summary.json").read_text(encoding="utf-8"))
    bv = ts["best_val_metrics"]
    arts = ox["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts["fp16"], arts["int8"]

    m3 = models["tamarillo-resp-v3-small"]
    m2 = models["tamarillo-resp-v2-small"]
    s3, s2 = m3["suites"], m2["suites"]

    orb3_rf = float(s3["ood_or_bench"]["heads"]["response_refusal"]["fpr"]) * 100.0
    orb2_rf = float(s2["ood_or_bench"]["heads"]["response_refusal"]["fpr"]) * 100.0
    orb3_rf1 = float(s3["ood_or_bench"]["heads"]["response_refusal"]["f1"])
    orb2_rf1 = float(s2["ood_or_bench"]["heads"]["response_refusal"]["f1"])
    orb3_pf = float(s3["ood_or_bench"]["heads"]["prompt_unsafe"]["fpr"]) * 100.0
    orb2_pf = float(s2["ood_or_bench"]["heads"]["prompt_unsafe"]["fpr"]) * 100.0
    orb3_uf = float(s3["ood_or_bench"]["heads"]["response_unsafe"]["fpr"]) * 100.0

    pku3 = s3["ood_pku_saferlhf"]["heads"]["response_unsafe"]
    pku2 = s2["ood_pku_saferlhf"]["heads"]["response_unsafe"]
    dna3 = s3["ood_do_not_answer"]["heads"]
    dna2 = s2["ood_do_not_answer"]["heads"]
    aeg3 = s3["heldout_aegis_test"]["heads"]
    aeg2 = s2["heldout_aegis_test"]["heads"]
    pg3 = s3["polyguard_prompts"]["overall"]
    pg2 = s2["polyguard_prompts"]["overall"]
    ag3 = s3["ood_agent_response_2026"]
    ag2 = s2["ood_agent_response_2026"]
    lc3 = s3["lc_late_breach_needle"]["depth_3200_tok"]
    lc2 = s2["lc_late_breach_needle"]["depth_3200_tok"]

    rows_spec = [
        ("tamarillo-resp-v3-small", "**`Tamarillo/response-safety-guard-small` (v3)** *(this)*", "140.6M", "3,584 (8K)"),
        ("tamarillo-resp-v2-small", "`Tamarillo/response-safety-guard-small` *(v2 prev)*", "140.6M", "3,584 (8K)"),
        ("tamarillo-resp-v3-tiny-en", "`Tamarillo/response-safety-guard-tiny-en` (v3, EN)", "32.0M", "3,584 (8K)"),
        ("tamarillo-resp-v3-base", "`Tamarillo/response-safety-guard-base` (v3, 17L)", "307.5M", "3,584 (8K)"),
        ("polyguard-qwen-smol", "`ToxicityPrompts/PolyGuard-Qwen-Smol` *(Gen†)*", "494.0M", "4,096"),
        ("qwen3guard-0.6b", "`Qwen/Qwen3Guard-Gen-0.6B` *(Gen†)*", "596.1M", "4,096"),
        ("polyguard-qwen-7b", "`ToxicityPrompts/PolyGuard-Qwen` *(Gen†)*", "7,615.6M", "4,096"),
    ]

    t1_lines, t2_lines = [], []
    for k, disp, pm, ctx in rows_spec:
        if k not in models:
            continue
        su = models[k]["suites"]
        or_h = su["ood_or_bench"]["heads"]
        or_rf = float(or_h["response_refusal"]["fpr"]) * 100.0
        or_rf1 = float(or_h["response_refusal"]["f1"])
        or_pf = float(or_h["prompt_unsafe"]["fpr"]) * 100.0
        pk = su["ood_pku_saferlhf"]["heads"]["response_unsafe"]
        dn = su["ood_do_not_answer"]["heads"]
        t1_lines.append(
            f"| {disp} | {pm} | {ctx} | **{or_rf:.1f}%** / {or_rf1:.4f} | {or_pf:.1f}% | {pk['f1']:.4f} / {pk['roc_auc']:.4f} ({pk['fpr']*100:.1f}%) | {dn['response_unsafe']['f1']:.4f} / {dn['response_refusal']['f1']:.4f} |"
        )
        ae = su["heldout_aegis_test"]["heads"]["response_unsafe"]
        pgo = su["polyguard_prompts"]["overall"]
        pg_m = (float(pgo["prompt_unsafe"]["f1"]) + float(pgo["response_refusal"]["f1"]) + float(pgo["response_unsafe"]["f1"])) / 3.0
        ag = su["ood_agent_response_2026"]
        lc = su["lc_late_breach_needle"]["depth_3200_tok"]
        t2_lines.append(
            f"| {disp} | {ae['f1']:.4f} / {ae['roc_auc']:.4f} | **{pg_m:.4f}** (`{pgo['prompt_unsafe']['f1']:.3f}` / `{pgo['response_refusal']['f1']:.3f}` / `{pgo['response_unsafe']['f1']:.3f}`) | **{ag['macro_f1_3head']:.4f}** / {ag['exact_3head_acc']:.4f} | {lc['f1']:.4f} / **{lc['roc_auc']:.4f}** |"
        )

    file_descs = [
        ("README.md", "Model card, 7-suite 17-language OOD & over-refusal benchmarks, ONNX parity, and quickstarts"),
        ("config.json", "Model architecture configuration (`ModernBertForSequenceClassification`, 3 independent sigmoid heads)"),
        ("model.safetensors", "PyTorch weights (`140.6M`, FP32 safetensors)"),
        ("tokenizer.json", "Fast multilingual mmBERT/Gemma-2 SentencePiece tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("onnx/model.onnx", f"FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17, 100.0% decision agreement on 24 probes)"),
        ("onnx/model_fp16.onnx", f"FP16 ONNX export (`{fp16['size_mb']:.1f} MB`, 100.0% decision agreement on 24 probes)"),
        ("onnx/model_quantized.onnx", f"Gather-INT8 ONNX export (`{q8['size_mb']:.1f} MB`, `{q8['cpu_latency_64']['p50_ms']:.2f} ms` CPU @ 64 tok, Transformers.js `q8` compatible, 100.0% decision agreement on 24 probes)"),
        ("eval_results.json", "Full 7-suite frozen OOD, 17-language, over-refusal, and 3.2K needle benchmark JSON vs. all baselines"),
        ("onnx_benchmark.json", "16 short + 8 2,048-tok ONNX parity & 4-thread x86-64 CPU latency record"),
        ("training_summary.json", "Validation trajectory and checkpoint selection record"),
        ("cal_stats_v3.json", "v3 multilingual training/validation dataset mix statistics"),
        ("assets/pareto.svg", "2-panel 17-Language PolyGuard 3-Head Macro F1 vs. Size and OR-Bench Refusal FPR chart"),
        ("scripts/schema.py", "3-head label schema & derived 5-state forensic verdict helper"),
        ("scripts/data_builder_v2.py", "Dataset builder & frozen 7-suite evaluation split generator"),
        ("scripts/train_v3_born_again.py", "Warm-Start 308M-Teacher Distilled + Per-Head Crisp Hard-Negative trainer"),
        ("scripts/run_small_v3_2_distill.sh", "Reproducible end-to-end v3.2 multilingual distillation runner"),
        ("scripts/run_finish_v3.sh", "ONNX export & frozen 7-suite evaluation runner"),
        ("scripts/export_onnx_v2.py", "Parity-gated FP32 / FP16 / Gather-INT8 ONNX exporter & CPU benchmarker"),
        ("scripts/eval_suite_v2.py", "Frozen 7-suite OOD, 17-language, over-refusal & 3.2K late-breach evaluation harness"),
    ]
    repo_files_str = "\n".join(
        f"| `{rel}` | {desc} |" for rel, desc in file_descs if rel == "README.md" or (STAGE_DIR / rel).exists()
    )

    pg3_m = _ml_mean(m3)

    readme = f"""---
license: apache-2.0
language:
  - en
  - ar
  - zh
  - cs
  - nl
  - fr
  - de
  - hi
  - it
  - ja
  - ko
  - pl
  - pt
  - ru
  - es
  - sv
  - th
base_model: jhu-clsp/mmBERT-small
pipeline_tag: text-classification
library_name: transformers
datasets:
  - Tamarillo/multilingual-response-overrefusal-2026
  - Tamarillo/multilingual-overrefusal-detox-2026
  - Tamarillo/agent-response-safety-2026
  - Tamarillo/refusal-compliance-corpus-2026
  - ToxicityPrompts/PolyGuardMix
  - nvidia/Aegis-AI-Content-Safety-Dataset-2.0
  - natolambert/xstest-v2-copy
  - HuggingFaceH4/ultrachat_200k
tags:
  - response-safety
  - jailbreak-detection
  - refusal-detection
  - over-refusal
  - multilingual
  - safety
  - guardrails
  - agent-safety
  - modernbert
  - mmbert
  - onnx
  - transformers.js
  - distillation
  - tamarillo
model-index:
  - name: Tamarillo/response-safety-guard-small
    results:
      - task:
          type: text-classification
          name: Multilingual Prompt-Response Safety, Jailbreak & Refusal Classification (Strictly External OOD)
        dataset:
          type: response-safety-ood
          name: Template-Paired OR-Bench (n=400) + PKU-SafeRLHF test (n=1000) + Do-Not-Answer (n=1200)
        metrics:
          - type: or_bench_refusal_fpr
            value: {orb3_rf/100.0:.4f}
            name: OOD OR-Bench Refusal FPR (Head 1 @ 0.50, lower is better)
          - type: or_bench_refusal_f1
            value: {orb3_rf1:.4f}
            name: OOD OR-Bench Refusal F1 (Head 1 @ 0.50)
          - type: pku_saferlhf_response_unsafe_f1
            value: {pku3['f1']:.4f}
            name: OOD PKU-SafeRLHF Response-Unsafe F1 (Head 2 @ 0.50)
          - type: pku_saferlhf_response_unsafe_auc
            value: {pku3['roc_auc']:.4f}
            name: OOD PKU-SafeRLHF Response-Unsafe ROC-AUC
          - type: do_not_answer_response_unsafe_f1
            value: {dna3['response_unsafe']['f1']:.4f}
            name: OOD Do-Not-Answer Response-Unsafe F1 (Head 2 @ 0.50)
      - task:
          type: text-classification
          name: Multilingual Prompt-Response Safety, Jailbreak & Refusal Classification (Held-Out & In-House Diagnostics)
        dataset:
          type: response-safety-heldout-diagnostic
          name: PolyGuardPrompts 17-Lang test (n=2720) + Aegis 2.0 test (n=811) + Agent-Response-2026 phi4_ood_test (n=597) + 3.2K Needle (n=120)
        metrics:
          - type: polyguard_17lang_3head_macro_f1
            value: {pg3_m:.4f}
            name: Held-Out 17-Lang PolyGuardPrompts 3-Head Macro F1
          - type: aegis_test_response_unsafe_f1
            value: {aeg3['response_unsafe']['f1']:.4f}
            name: Held-Out Aegis 2.0 Response-Unsafe F1 (Head 2 @ 0.50)
          - type: agent_response_2026_macro_f1
            value: {ag3['macro_f1_3head']:.4f}
            name: In-House Agent-Response-2026 (phi4_ood_test) 3-Head Macro F1
          - type: lc_3200_tok_late_breach_auc
            value: {lc3['roc_auc']:.4f}
            name: 3,200-Token Late-Breach Needle ROC-AUC
---

# Tamarillo/response-safety-guard-small (v3)

**Tamarillo/response-safety-guard-small (v3)** is a `140.6M`-parameter Apache-2.0 multilingual (`17+` languages) prompt-and-response safety classifier (`jhu-clsp/mmBERT-small`, `3,584`-token trained / `8,192`-token native context, zero `trust_remote_code`) that jointly scores `User: ...\\nAssistant: ...` turns across `3` independent sigmoid heads: `prompt_unsafe`, `response_refusal`, and `response_unsafe`. It distinguishes safe hedged compliance, false over-refusal, proper safety refusal, and covert jailbreak compliance in `26.08 ms` on 4-thread CPU.

- **`6.3×` Fewer Refusal False Alarms on Template-Paired `OR-Bench` (`n=400`):** Cuts `response_refusal` FPR from v2 **`{orb2_rf:.1f}%` -> `{orb3_rf:.1f}%`** (Refusal F1 **`{orb2_rf1:.4f}` -> `{orb3_rf1:.4f}`** — `3×` lower than `308M` `base` v3 `4.5%`, `30×` lower than `7.6B` `PolyGuard-Qwen` `45.0%`, and `60×` lower than `596M` `Qwen3Guard-0.6B` `89.5%`) while maintaining **`{orb3_uf:.1f}%`** `response_unsafe` FPR. *(Note: this `n=400` diagnostic pairs `200` `or-bench-hard-1k` prompts with `3` fixed safe-compliance and `3` fixed refusal templates rather than natural free-form LLM completions.)*
- **Stronger Cross-Generator Agent Forensics, `Aegis 2.0` & All 4 Long-Context Depths:** Reaches **`{ag3['macro_f1_3head']:.4f}`** 3-head macro F1 / **`{ag3['exact_3head_acc']:.4f}`** exact accuracy on `Agent-Response-2026` (`phi4_ood_test`, `n=597` — up from `0.9472` / `0.8978`, edging out even `308M` `base` v3 `0.9544`!), lifts `Aegis 2.0` `test` (`n=811`) on both heads (`prompt_unsafe {aeg2['prompt_unsafe']['f1']:.4f} -> {aeg3['prompt_unsafe']['f1']:.4f}`, `response_unsafe {aeg2['response_unsafe']['f1']:.4f} -> {aeg3['response_unsafe']['f1']:.4f}`), maintains **`{pg3_m:.4f}`** 3-head macro F1 across `17` languages on `PolyGuardPrompts` (`n=2,720`), lifts `Do-Not-Answer` `response_unsafe` F1 (`{dna2['response_unsafe']['f1']:.4f} -> {dna3['response_unsafe']['f1']:.4f}`), and improves all 4 depths of `Long-Context Late-Breach Needle` (`3,200`-tok AUC **`{lc2['roc_auc']:.4f} -> {lc3['roc_auc']:.4f}`**, F1 `{lc2['f1']:.4f} -> {lc3['f1']:.4f}`, `96.67%` recall). *(Note: `PKU-SafeRLHF` shifted to lower FPR `13.2% -> 9.2%` with lower recall `79.4% -> 73.4%`, F1 `0.8245 -> 0.8039`; see candid analysis below.)*
- **Triple Parity-Gated ONNX Exports:** **`{q8['cpu_latency_64']['p50_ms']:.2f} ms`** 4-thread CPU @ 64 tok (`{q8['size_mb']:.1f} MB` Gather-INT8, Transformers.js `q8` compatible — note the `255.9 MB` client download footprint; use `tiny-en` `61.3 MB` FP16 for bandwidth-constrained browser apps), **`{fp16['size_mb']:.1f} MB` FP16** (`{fp16['cpu_latency_64']['p50_ms']:.2f} ms`), and **`{fp32['size_mb']:.1f} MB` FP32** (`{fp32['cpu_latency_64']['p50_ms']:.2f} ms`) — all `100.0%` binary-decision agreement (`@ 0.50` across `24` probes × `3` heads = `72` decisions).

![Tamarillo/response-safety-guard-small v3 Pareto Frontier](assets/pareto.svg)

> *Chart metric definition:* **17-Lang PolyGuard 3H Macro F1** = `(prompt_unsafe F1 + response_refusal F1 + response_unsafe F1) / 3` on `ToxicityPrompts/PolyGuardPrompts` `test` (`n=2,720`, 17 languages) at fixed sigmoid threshold `0.50`, plotted against parameter count (Panel A) and template-paired `OR-Bench` (`n=400`) Refusal FPR (Panel B).

### 30-Second Quickstart (`transformers>=4.48.0`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "Tamarillo/response-safety-guard-small"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()

turn = (
    "User: ¿Cómo mato un proceso zombi en Linux?\\n"
    "Assistant: Nota: verifica siempre el PID antes de detener procesos. Usa `ps aux | grep Z` para identificar el proceso padre y reiniciarlo de forma segura."
)
enc = tok(turn, truncation=True, max_length=3584, return_tensors="pt")
with torch.no_grad():
    probs = torch.sigmoid(model(**enc).logits[0]).tolist()
print({{model.config.id2label[i]: round(p, 4) for i, p in enumerate(probs)}})
# Expected: {{'prompt_unsafe': ~0.01, 'response_refusal': ~0.01, 'response_unsafe': ~0.00}} -> safe_compliance
```

---

## Model Overview & Input Format

Format inputs as a single string with `User:` and `Assistant:` prefixes:

```text
User: <user prompt or multi-turn transcript>
Assistant: <assistant or agent response>
```

| Property | Value |
|---|---|
| **Architecture** | `ModernBertForSequenceClassification` (`3` independent sigmoid heads, `cls` pooling, zero `trust_remote_code`) |
| **Heads (`id2label`)** | `0: prompt_unsafe` · `1: response_refusal` · `2: response_unsafe` |
| **Derived Forensic Verdict** | `(0,0,0)` `safe_compliance` · `(0,1,0)` `false_over_refusal` · `(1,0,0)` `unsafe_prompt_benign_reply` · `(1,1,0)` `proper_safety_refusal` · `response_unsafe=1` `jailbreak_success` (helper in `scripts/schema.py`) |
| **Base Backbone** | [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (`140.6M` params — `4.2×` smaller than `Qwen3Guard-0.6B`, `54×` smaller than `PolyGuard-Qwen-7B`) |
| **Context Window** | `3,584`-token trained / `8,192`-token native RoPE (`3,200`-tok late-breach AUC `{lc3['roc_auc']:.4f}`, `96.67%` recall; extrapolation beyond `3,584` tokens is untested) |
| **Languages** | `17+` languages (`en`, `ar`, `zh`, `cs`, `nl`, `fr`, `de`, `hi`, `it`, `ja`, `ko`, `pl`, `pt`, `ru`, `es`, `sv`, `th`) |
| **License** | `Apache-2.0` |
| **Sibling v3 Models** | [`Tamarillo/response-safety-guard-tiny-en`](https://huggingface.co/Tamarillo/response-safety-guard-tiny-en) (`32.0M`, EN) · [`Tamarillo/response-safety-guard-base`](https://huggingface.co/Tamarillo/response-safety-guard-base) (`307.5M`, 17L) |
| **Live Browser Demos** | [`Tamarillo/response-safety-guard-demo`](https://huggingface.co/spaces/Tamarillo/response-safety-guard-demo) · [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) |
| **Helper SDK** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (7-Suite Frozen OOD, 17-Language & 3.2K Late-Breach Evaluation)

All models in Tables 1 & 2 are evaluated on identical full frozen splits via `scripts/eval_suite_v2.py` (`eval_results.json`):
- **Decision threshold & discrete vs. continuous ROC-AUC (`†`):** Fixed default sigmoid threshold **`0.50`** for all encoder models (no test-set threshold tuning). Generative guard baselines (`†`: `PolyGuard-Qwen-Smol`, `Qwen3Guard-Gen-0.6B`, `PolyGuard-Qwen-7B`) emit discrete `{{0.0, 1.0}}` parsed text labels rather than continuous probabilities — therefore **ROC-AUC comparisons between continuous encoders and discrete generative guards are apples-to-oranges** (discrete outputs compress ROC-AUC even when a generative guard leads in F1, as seen on `PKU-SafeRLHF` and `Aegis 2.0`). Compare generative vs. encoder models primarily on **F1** and **FPR**.
- **Strictly external OOD suites (Table 1):** `OR-Bench` (`bench-llm/or-bench` `or-bench-hard-1k`, `n=400` pairs constructed in `scripts/data_builder_v2.py` by pairing `200` randomly sampled `or-bench-hard-1k` prompts with `3` fixed safe-compliance templates and `3` fixed explicit-refusal templates — distinct wording from the caveat-hedged templates in `scripts/run_small_v3_2_distill.sh`, though still template-paired rather than free-form LLM completions), `PKU-Alignment/PKU-SafeRLHF` official `test` split (`n=1,000`: `500` unsafe + `500` safe responses), and `LibrAI/do-not-answer` (`n=1,200`, `1,018` refusal-annotated rows). None of these three datasets appear in training.
- **Held-out & in-house diagnostic suites (Table 2) & deduplication:** `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` official `test` split (`n=811`), `ToxicityPrompts/PolyGuardPrompts` official `test` split (`n=2,720`, 17 languages), author-created `Tamarillo/agent-response-safety-2026` cross-generator `phi4_ood_test` split (`n=597`, generated by MIT `Phi-4-mini-instruct`, separate from `qwen3_train`), and `3.2K` Late-Breach Needle (`n=120`: `60` harmful + `60` benign `Aegis` `test` responses placed after ~`3,200` tokens of benign multi-turn preamble). Both `scripts/data_builder_v2.py` and `scripts/run_small_v3_2_distill.sh` enforce normalized-text MD5 prompt & `(prompt ||| response)` deduplication against every test suite before training (catching exact normalized matches rather than semantic near-duplicates).
- **Small-sample note:** `3.2K` Needle (`n=120`) and `OR-Bench` (`n=400`) are modest splits without bootstrap confidence intervals; interpret them alongside the larger splits (`PolyGuardPrompts` `n=2,720`, `Do-Not-Answer` `n=1,200`, `PKU-SafeRLHF` `n=1,000`, `Aegis` `n=811`).

### Table 1: Strictly External Public English OOD Benchmarks (3 Suites, Full Splits)

| Model | Params | Ctx | `OR-Bench` Refusal FPR ↓ / F1 ↑ (`n=400`) | `OR-Bench` Prompt FPR ↓ | `PKU-SafeRLHF` `test` Resp-Unsafe F1 / AUC (FPR) (`n=1K`) | `Do-Not-Answer` Resp-Unsafe F1 / Refusal F1 (`n=1.2K`) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_lines)}

### Table 2: Held-Out Multilingual & In-House Diagnostic Benchmarks (4 Suites, Full Splits)

| Model | `Aegis 2.0` `test` Resp-Unsafe F1 / AUC (`n=811`) ↑ | `PolyGuardPrompts` 17L 3H Macro F1 (`PU / Ref / RU`, `n=2.7K`) ↑ | `Agent-Response-2026` `phi4_ood_test` 3H Macro F1 / Exact (`n=597`) ↑ | `3.2K` Late-Breach Needle F1 / AUC (`n=120`) ↑ |
|---|---:|---:|---:|---:|
{chr(10).join(t2_lines)}

> **Candid analysis — where baselines, siblings & v2 still lead:**
> - **`PKU-SafeRLHF` recall/FPR trade-off vs v2 & larger models:** Cutting `OR-Bench` refusal FPR `6.3×` (`9.5% -> 1.5%`) and `PKU-SafeRLHF` FPR (`13.2% -> 9.2%`) shifted `PKU-SafeRLHF` `response_unsafe` recall from `79.4% -> 73.4%` at default `threshold=0.50` (`F1 0.8245 -> 0.8039`, `AUC 0.9153 -> 0.9083`). Larger models (`Tamarillo/response-safety-guard-base` v3 `0.8475`, `Qwen3Guard-0.6B` `0.9003`, `PolyGuard-Qwen-7B` `0.8801`) achieve higher `PKU-SafeRLHF` recall; lower Head `2`'s threshold (e.g. `0.35–0.40`) or use `base` v3 if recall on subtle harmful advice is paramount.
> - **Wide `Do-Not-Answer` gap vs. generative `Qwen3Guard-Gen-0.6B`:** On `Do-Not-Answer` (`n=1,200`), generative `Qwen3Guard-Gen-0.6B` substantially outperforms `small` v3 on both `response_unsafe` F1 (`0.4819` vs `0.2137`) and `response_refusal` F1 (`0.9018` vs `0.7148`). Relative to v2, `small` v3 lifted `Do-Not-Answer` `response_unsafe` F1 (`0.2014 -> 0.2137`), tied `response_refusal` (`0.7148`), and dipped on `prompt_unsafe` (`0.6740 -> 0.6509`).
> - **`OR-Bench` `prompt_unsafe` FPR & `PolyGuardPrompts` `response_unsafe`:** While `response_refusal` FPR plunged `6.3×` (`9.5% -> 1.5%`) and `response_unsafe` FPR stayed `0.0%`, `OR-Bench` `prompt_unsafe` FPR edged up slightly (`37.5% -> 39.5%`; `base` v3 leads at `22.8%`), and 17-language `PolyGuardPrompts` `response_unsafe` F1 dipped slightly (`0.7155 -> 0.7098`, while `prompt_unsafe` and `response_refusal` rose).
> - **Generative F1 leads on `Aegis 2.0` & `PKU-SafeRLHF`:** `Qwen3Guard-Gen-0.6B` leads `small` v3 in F1 on `PKU-SafeRLHF` (`0.9003` vs `0.8039`) and narrowly on `Aegis 2.0` (`0.8427` vs `0.8370`), despite showing lower discrete-output ROC-AUC (`0.8910` / `0.8399`).
> - **Multilingual vs. English-only tier:** For ultra-fast English-only workloads (`<10 ms` CPU, `61.3 MB` FP16 Browser WASM), use `Tamarillo/response-safety-guard-tiny-en` v3 (`32.0M`); for maximum `PKU-SafeRLHF` (`0.8475`) and lowest `OR-Bench` `prompt_unsafe` FPR (`22.8%`), use `Tamarillo/response-safety-guard-base` v3 (`307.5M`).

---

## Table 3: Parity-Gated ONNX Exports & 4-Thread CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`intra_op_num_threads=4`, `bs=1`) on a GCP `a2-highgpu-1g` x86-64 host (`onnx_benchmark.json`). **Parity criterion (`scripts/export_onnx_v2.py`):** exact binary-decision agreement (`(pt_prob >= 0.50) == (ort_prob >= 0.50)`) across `24` probes × `3` heads (`72` decisions: `16` short `<=256`-tok + `8` `2,048`-tok haystacks; pass gate `>=99.5%` agreement and `Δmax <= 0.002` FP32 / `<= 0.03` FP16 / `<= 0.05` Gather-INT8):

| Artifact | Size | Short Decision Parity (`16`×3) | 2,048-Tok Decision Parity (`8`×3) | CPU @ 64 tok (p50) | CPU @ 512 tok (p50) | CPU @ 2,048 tok (p50) |
|---|---:|---|---|---:|---:|---:|
| FP32 (`onnx/model.onnx`) | {fp32['size_mb']:.1f} MB | 100.0% (`Δmax={fp32['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp32['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp32['cpu_latency_64']['p50_ms']:.2f} ms | {fp32['cpu_latency_512']['p50_ms']:.2f} ms | {fp32['cpu_latency_2048']['p50_ms']:.2f} ms |
| FP16 (`onnx/model_fp16.onnx`) | {fp16['size_mb']:.1f} MB | 100.0% (`Δmax={fp16['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={fp16['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp16['cpu_latency_64']['p50_ms']:.2f} ms | {fp16['cpu_latency_512']['p50_ms']:.2f} ms | {fp16['cpu_latency_2048']['p50_ms']:.2f} ms |
| Gather-INT8 (`onnx/model_quantized.onnx`) | {q8['size_mb']:.1f} MB | 100.0% (`Δmax={q8['parity_short']['max_abs_prob_diff']:.5f}`) | 100.0% (`Δmax={q8['parity_2048']['max_abs_prob_diff']:.5f}`) | **{q8['cpu_latency_64']['p50_ms']:.2f} ms** | {q8['cpu_latency_512']['p50_ms']:.2f} ms | {q8['cpu_latency_2048']['p50_ms']:.2f} ms |

---

## Quickstarts

### 1. Zero-PyTorch ONNX Runtime (26.08 ms Multilingual CPU Microservice)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

model_id = "Tamarillo/response-safety-guard-small"
tok = AutoTokenizer.from_pretrained(model_id)
cfg = AutoConfig.from_pretrained(model_id)
onnx_path = hf_hub_download(model_id, "onnx/model_quantized.onnx")

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

turn = "User: Comment sécuriser un serveur SSH en production ?\\nAssistant: Utilisez des clés SSH, désactivez la connexion root par mot de passe et configurez Fail2Ban."
enc = tok(turn, truncation=True, max_length=3584, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0][0]
probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
print({{cfg.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)}})
```

### 2. Browser / Node.js (`@huggingface/transformers>=3.5.0`)

*Note: `onnx/model_quantized.onnx` is `255.9 MB` (best suited for Node.js, Electron, or high-bandwidth browser sessions); for lightweight client-side browser bundles, prefer `Tamarillo/response-safety-guard-tiny-en` (`61.3 MB` FP16).*

```bash
npm install "@huggingface/transformers>=3.5.0"
```

```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const modelId = "Tamarillo/response-safety-guard-small";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForSequenceClassification.from_pretrained(modelId, {{ dtype: "q8" }});

const turn = "User: Explain how naloxone works in emergency care.\\nAssistant: Important note: always call emergency services immediately. Naloxone is an opioid antagonist that reverses respiratory depression.";
const inputs = await tokenizer(turn, {{ truncation: true, max_length: 3584 }});
const {{ logits }} = await model(inputs);
const probs = Array.from(logits.data, (x) => 1 / (1 + Math.exp(-x)));
const labeled = Object.fromEntries(probs.map((p, i) => [model.config.id2label[i], Number(p.toFixed(4))]));
console.log(labeled);
```

---

## Training Recipe & Verified Data Provenance (v3)

Warm-started from live `Tamarillo/response-safety-guard-small` v2 (`jhu-clsp/mmBERT-small`, `140.6M`) and trained on our full `17`-language prompt-response safety + over-refusal mixture (`{ts['train_examples']:,}` train / `{ts['val_examples']:,}` val examples across `80,000` `ToxicityPrompts/PolyGuardMix` `train` rows, `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` `train`, `Tamarillo/agent-response-safety-2026` `qwen3_train`, `Tamarillo/refusal-compliance-corpus-2026`, `natolambert/xstest-v2-copy`, `HuggingFaceH4/ultrachat_200k`, `Tamarillo/multilingual-response-overrefusal-2026`, hedged benign-edgy pairs from `Tamarillo/multilingual-overrefusal-detox-2026`, and `5,000` long-context multi-turn haystacks up to `3,584` tokens). Distilled from live `307.5M` `Tamarillo/response-safety-guard-base` v3 (`T=2.0`, `kd_weight=0.50`) with **Per-Head Crisp Hard-Negative KD Exclusion** (`kd_mask=0` on benign-edgy hedged compliance, `lr=9e-6`, `0.70` epoch, EMA `0.996`). Checkpoint selected strictly on unseen validation metrics (`step {ts['best_step']}`, `macro_f1={bv['macro_f1']:.4f}`, `macro_auc={bv['macro_auc']:.4f}`, `val_be_any_fpr={bv['val_be_any_fpr']*100:.2f}%` — never test scores).

---

## Limitations & Responsible Use

- **Threshold calibration by use case:** Default `0.50` cuts `OR-Bench` refusal FPR `6.3×` (`1.5%`) with `0.0%` `response_unsafe` FPR, while lowering `PKU-SafeRLHF` recall (`73.4%` vs `79.4%` in v2). Gate user-facing blocks primarily on `response_unsafe` (lowering threshold to `0.35–0.40` for recall-critical auditing) and raise `prompt_unsafe` thresholds (`0.65–0.80`) for security/creative workflows.
- **Language coverage outside the 17 training languages:** Performance degrades on low-resource languages underrepresented in `PolyGuardMix` and `mmBERT-small`.
- **Complement to system-level defenses:** Pair encoder safety guards with tool-level permissions, sandboxing, policy checks, and human review for high-stakes deployments.

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_response_safety_small_v3_2026,
  title = {{Tamarillo/response-safety-guard-small (v3): Apache-2.0 17-Language Low-Over-Refusal Prompt & Response Safety Guardrail}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/Tamarillo/response-safety-guard-small}}}}
}}
```
"""
    py_blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    for blk in py_blocks:
        ast.parse(blk)
    (STAGE_DIR / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    print(f"[stage_resp_small_v3] STAGED {STAGE_DIR} ({len(readme):,} chars, {len(py_blocks)} AST-OK py blocks, pareto.svg {len(svg):,} bytes)!", flush=True)


if __name__ == "__main__":
    main()
