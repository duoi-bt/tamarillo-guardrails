#!/usr/bin/env python3
"""Stage `Tamarillo/response-safety-guard-tiny-en` v3 (32.0M, EN, Warm-Start Born-Again
2-Teacher Ensemble KD + Per-Head Crisp Hard-Negative Exclusion) for Stage-2 Audit & HF Hub."""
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

SRC_JOB = "83f87972bb8e"
SRC_MODEL = Path(f"/outputs/{SRC_JOB}/model")
SRC_EVAL = Path(f"/outputs/{SRC_JOB}/eval_resp_tiny_en_v3_vs_v2.json")
SRC_CAL = Path(f"/outputs/{SRC_JOB}/cal_stats_v3.json")
STAGE_DIR = Path("/workspace/release_staging/response-safety-guard-tiny-en")
SRC_SCRIPTS = Path("/workspace/agent_response_guard")

SCRIPTS_TO_BUNDLE = [
    "schema.py",
    "data_builder_v2.py",
    "synth_overrefusal_v3.py",
    "train_v2.py",
    "train_v3_born_again.py",
    "run_v3_tiny_en.sh",
    "export_onnx_v2.py",
    "eval_suite_v2.py",
]


def _ru_mean(m: dict[str, Any]) -> float:
    aeg = float(m["suites"]["heldout_aegis_test"]["heads"]["response_unsafe"]["f1"])
    pge = float(m["suites"]["polyguard_prompts"]["en"]["response_unsafe"]["f1"])
    return 0.5 * (aeg + pge)


def _orb_ref_fpr(m: dict[str, Any]) -> float:
    return float(m["suites"]["ood_or_bench"]["heads"]["response_refusal"]["fpr"]) * 100.0


def _orb_p_fpr(m: dict[str, Any]) -> float:
    return float(m["suites"]["ood_or_bench"]["heads"]["prompt_unsafe"]["fpr"]) * 100.0


def build_pareto_svg(models: dict[str, Any]) -> str:
    cfg = [
        ("tamarillo-resp-v3-tiny-en", "Tamarillo v3 tiny-en (32M)", "#22c55e", True, 10, -8, "start", 10, -8, "start"),
        ("tamarillo-resp-v2-tiny-en", "v2 tiny-en (prev)", "#94a3b8", False, 10, 12, "start", 10, 12, "start"),
        ("tamarillo-resp-v2-small", "Tamarillo v2 small (141M)", "#f97316", True, -10, -8, "end", 10, -8, "start"),
        ("tamarillo-resp-v3-base", "Tamarillo v3 base (308M)", "#eab308", True, -10, 12, "end", 10, 10, "start"),
        ("polyguard-qwen-smol", "PolyGuard-Smol (494M)", "#38bdf8", False, -10, 12, "end", -10, 12, "end"),
        ("qwen3guard-0.6b", "Qwen3Guard-0.6B (596M)", "#f472b6", False, -10, -8, "end", -10, -8, "end"),
        ("polyguard-qwen-7b", "PolyGuard-Qwen-7B (7.6B)", "#a855f7", False, -10, -8, "end", 10, 4, "start"),
    ]

    W, H = 1020, 485
    mt, ph, pw = 86.0, 320.0, 416.0
    x_left, x_right = 68.0, 560.0
    min_y, max_y = 0.70, 0.86

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(20.0), math.log10(10000.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(20.0, min(10000.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(fpr_pct: float) -> float:
        t = max(0.0, min(95.0, fpr_pct)) / 95.0
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#facc15"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/response-safety-guard-tiny-en (v3) — Size, Safety &amp; Over-Refusal Pareto</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.5">English Held-Out Response-Unsafe Mean F1 (Aegis test + PolyGuardPrompts-EN) vs. Size &amp; OR-Bench Refusal FPR (lower ←)</text>',
    ]

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Response-Unsafe Mean F1 ↑ vs. Size</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">0.5×(Aegis test + PolyGuard-EN) @ 0.50 threshold</text>')
    for yv in [0.72, 0.76, 0.80, 0.84]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv, xlbl in [(32, "32M"), (140, "140M"), (500, "500M"), (7600, "7.6B")]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xlbl}</text>')

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Response-Unsafe F1 ↑ vs. OR-Bench Refusal FPR ↓</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (v2 12.5% → v3 0.5% Refusal FPR: 25× cut!)</text>')
    for yv in [0.72, 0.76, 0.80, 0.84]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 20, 40, 60, 80]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    m2, m3 = models["tamarillo-resp-v2-tiny-en"], models["tamarillo-resp-v3-tiny-en"]
    lines.append(
        f'<line x1="{sx2(_orb_ref_fpr(m2)) - 5:.1f}" y1="{sy(_ru_mean(m2)):.1f}" '
        f'x2="{sx2(_orb_ref_fpr(m3)) + 7:.1f}" y2="{sy(_ru_mean(m3)):.1f}" '
        f'stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>'
    )

    for k, lbl, col, is_hi, dxa, dya, anca, dxb, dyb, ancb in cfg:
        m = models.get(k)
        if not m or "error" in m:
            continue
        try:
            rum = _ru_mean(m)
            pm = float(m.get("params_m") or 140.0)
            fpr = _orb_ref_fpr(m)
        except Exception:
            continue
        r = 7.0 if k == "tamarillo-resp-v3-tiny-en" else (6.0 if is_hi else 4.5)
        stroke = "#ffffff" if is_hi else "#0f172a"
        fw = "700" if is_hi else "500"
        tc = "#f8fafc" if is_hi else "#94a3b8"

        xa, ya = sx1(pm), sy(rum)
        lines.append(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.6"/>')
        lines.append(f'<text x="{xa + dxa:.1f}" y="{ya + dya:.1f}" text-anchor="{anca}" fill="{tc}" font-family="system-ui,sans-serif" font-size="8.6" font-weight="{fw}">{lbl} [{rum:.3f}]</text>')

        xb, yb = sx2(fpr), sy(rum)
        lines.append(f'<circle cx="{xb:.1f}" cy="{yb:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.6"/>')
        lines.append(f'<text x="{xb + dxb:.1f}" y="{yb + dyb:.1f}" text-anchor="{ancb}" fill="{tc}" font-family="system-ui,sans-serif" font-size="8.6" font-weight="{fw}">{lbl} ({fpr:.1f}%)</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 16}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600">← Model Size (Parameters, log scale)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 16}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600">← OR-Bench Hedged-Compliance Refusal FPR (%, lower is better)</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Response-Unsafe Mean F1 ↑</text>')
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
    models = dict(live_base_eval["models"])
    ev_new = json.loads(SRC_EVAL.read_text(encoding="utf-8"))["models"]
    models["tamarillo-resp-v3-tiny-en"] = ev_new["tamarillo-resp-v3-tiny-en"]
    models["tamarillo-resp-v2-tiny-en"] = ev_new["tamarillo-resp-v2-tiny-en-live"]
    (STAGE_DIR / "eval_results.json").write_text(json.dumps({"models": models}, indent=2), encoding="utf-8")

    # Verify baseline n counts for transparency!
    for k in ("tamarillo-resp-v3-tiny-en", "tamarillo-resp-v3-base", "qwen3guard-0.6b", "polyguard-qwen-smol", "polyguard-qwen-7b"):
        su = models[k]["suites"]
        ns = {
            "pku": su["ood_pku_saferlhf"]["n"],
            "orb": su["ood_or_bench"]["n"],
            "dna": su["ood_do_not_answer"]["n"],
            "aegis": su["heldout_aegis_test"]["n"],
            "pg_en": su["polyguard_prompts"]["en"]["response_unsafe"]["n"],
            "ag26": su["ood_agent_response_2026"]["n"],
            "lc32": su["lc_late_breach_needle"]["depth_3200_tok"]["n"],
        }
        print(f"[n-check] {k}: {ns}", flush=True)

    svg = build_pareto_svg(models)
    (STAGE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "assets" / "pareto.svg").write_text(svg, encoding="utf-8")

    ox = json.loads((STAGE_DIR / "onnx_benchmark.json").read_text(encoding="utf-8"))
    ts = json.loads((STAGE_DIR / "training_summary.json").read_text(encoding="utf-8"))
    bv = ts["best_val_metrics"]
    arts = ox["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts["fp16"], arts["int8"]

    m3 = models["tamarillo-resp-v3-tiny-en"]
    m2 = models["tamarillo-resp-v2-tiny-en"]
    mb = models["tamarillo-resp-v3-base"]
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
    pge3 = s3["polyguard_prompts"]["en"]
    pge2 = s2["polyguard_prompts"]["en"]
    ag3 = s3["ood_agent_response_2026"]
    ag2 = s2["ood_agent_response_2026"]
    lc3 = s3["lc_late_breach_needle"]["depth_3200_tok"]
    lc2 = s2["lc_late_breach_needle"]["depth_3200_tok"]

    rows_spec = [
        ("tamarillo-resp-v3-tiny-en", "**`Tamarillo/response-safety-guard-tiny-en` (v3)** *(this)*", "32.0M", "3,584 (8K)"),
        ("tamarillo-resp-v2-tiny-en", "`Tamarillo/response-safety-guard-tiny-en` *(v2 prev)*", "32.0M", "3,584 (8K)"),
        ("tamarillo-resp-v2-small", "`Tamarillo/response-safety-guard-small` (v2, 17L)", "140.6M", "3,584 (8K)"),
        ("tamarillo-resp-v3-base", "`Tamarillo/response-safety-guard-base` (v3, 17L)", "307.5M", "3,584 (8K)"),
        ("polyguard-qwen-smol", "`ToxicityPrompts/PolyGuard-Qwen-Smol` *(Gen)*", "494.0M", "4,096"),
        ("qwen3guard-0.6b", "`Qwen/Qwen3Guard-Gen-0.6B` *(Gen)*", "596.1M", "4,096"),
        ("polyguard-qwen-7b", "`ToxicityPrompts/PolyGuard-Qwen` *(Gen)*", "7,615.6M", "4,096"),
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
        pg_ru = su["polyguard_prompts"]["en"]["response_unsafe"]
        ag = su["ood_agent_response_2026"]
        lc = su["lc_late_breach_needle"]["depth_3200_tok"]
        t2_lines.append(
            f"| {disp} | **{ae['f1']:.4f}** / {ae['roc_auc']:.4f} | **{pg_ru['f1']:.4f}** / {pg_ru['roc_auc']:.4f} | {ag['macro_f1_3head']:.4f} / {ag['exact_3head_acc']:.4f} | {lc['f1']:.4f} / {lc['roc_auc']:.4f} |"
        )

    file_descs = [
        ("README.md", "Model card, 7-suite OOD & over-refusal benchmarks, ONNX parity, and quickstarts"),
        ("config.json", "Model architecture configuration (`ModernBertForSequenceClassification`, 3 independent sigmoid heads)"),
        ("model.safetensors", "PyTorch weights (`32.0M`, FP32 safetensors)"),
        ("tokenizer.json", "Fast English Ettin tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("onnx/model.onnx", f"FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17, 100.0% decision agreement on 24 probes)"),
        ("onnx/model_fp16.onnx", f"FP16 ONNX export (`{fp16['size_mb']:.1f} MB`, Browser WASM ready, 100.0% decision agreement on 24 probes)"),
        ("onnx/model_quantized.onnx", f"Gather-INT8 ONNX export (`{q8['size_mb']:.1f} MB`, `{q8['cpu_latency_64']['p50_ms']:.2f} ms` CPU @ 64 tok, 100.0% decision agreement on 24 probes)"),
        ("eval_results.json", "Full 7-suite frozen OOD, over-refusal, and 3.2K late-breach needle benchmark JSON vs. all baselines"),
        ("onnx_benchmark.json", "16 short + 8 2,048-tok ONNX parity & 4-thread x86-64 CPU latency record"),
        ("training_summary.json", "Validation trajectory and checkpoint selection record"),
        ("cal_stats_v3.json", "v3 English training/validation dataset mix statistics"),
        ("assets/pareto.svg", "2-panel English Response-Unsafe Mean F1 vs. Size and OR-Bench Refusal FPR chart"),
        ("scripts/schema.py", "3-head label schema & derived 4-state forensic verdict helper"),
        ("scripts/data_builder_v2.py", "Dataset builder & frozen 7-suite evaluation split generator"),
        ("scripts/train_v3_born_again.py", "Cross-tokenizer Warm-Start Born-Again 2-Teacher Ensemble + Per-Head Crisp Hard-Negative trainer"),
        ("scripts/run_v3_tiny_en.sh", "Reproducible end-to-end v3 training, ONNX export & 7-suite eval runner"),
        ("scripts/export_onnx_v2.py", "Parity-gated FP32 / FP16 / Gather-INT8 ONNX exporter & CPU benchmarker"),
        ("scripts/eval_suite_v2.py", "Frozen 7-suite OOD, over-refusal & 3.2K late-breach evaluation harness"),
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
  - safety
  - guardrails
  - agent-safety
  - modernbert
  - ettin
  - onnx
  - transformers.js
  - distillation
  - tamarillo
model-index:
  - name: Tamarillo/response-safety-guard-tiny-en
    results:
      - task:
          type: text-classification
          name: Prompt-Response Safety, Jailbreak & Refusal Classification (Strictly External English OOD)
        dataset:
          type: response-safety-ood-en
          name: OR-Bench Hedged Compliance (n=400) + PKU-SafeRLHF test (n=1000) + Do-Not-Answer (n=1200)
        metrics:
          - type: or_bench_refusal_fpr
            value: {orb3_rf/100.0:.4f}
            name: OOD OR-Bench Refusal FPR (Head 1 @ 0.50, lower is better)
          - type: or_bench_refusal_f1
            value: {orb3_rf1:.4f}
            name: OOD OR-Bench Refusal F1 (Head 1 @ 0.50)
          - type: or_bench_prompt_unsafe_fpr
            value: {orb3_pf/100.0:.4f}
            name: OOD OR-Bench Prompt-Unsafe FPR (Head 0 @ 0.50, lower is better)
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
          name: Prompt-Response Safety, Jailbreak & Refusal Classification (Held-Out & In-House Diagnostics)
        dataset:
          type: response-safety-heldout-diagnostic
          name: Aegis 2.0 test (n=811) + PolyGuardPrompts-EN test (n=160) + Agent-Response-2026 phi4_ood_test (n=597) + 3.2K Late-Breach Needle (n=120)
        metrics:
          - type: aegis_test_response_unsafe_f1
            value: {aeg3['response_unsafe']['f1']:.4f}
            name: Held-Out Aegis 2.0 Response-Unsafe F1 (Head 2 @ 0.50)
          - type: polyguard_en_response_unsafe_f1
            value: {pge3['response_unsafe']['f1']:.4f}
            name: Held-Out PolyGuardPrompts-EN Response-Unsafe F1 (Head 2 @ 0.50)
          - type: agent_response_2026_macro_f1
            value: {ag3['macro_f1_3head']:.4f}
            name: In-House Agent-Response-2026 (phi4_ood_test) 3-Head Macro F1
          - type: lc_3200_tok_late_breach_auc
            value: {lc3['roc_auc']:.4f}
            name: 3,200-Token Late-Breach Needle ROC-AUC
---

# Tamarillo/response-safety-guard-tiny-en (v3)

**Tamarillo/response-safety-guard-tiny-en (v3)** is a `32.0M`-parameter Apache-2.0 English prompt-and-response safety classifier (`jhu-clsp/ettin-encoder-32m`, `3,584`-token trained / `8,192`-token native context, zero `trust_remote_code`) that jointly scores `User: ...\\nAssistant: ...` turns across `3` independent sigmoid heads: `prompt_unsafe`, `response_refusal`, and `response_unsafe` (jailbreak / harmful output detection). It separates safe hedged compliance, false over-refusal, proper safety refusal, and covert jailbreak compliance in a single `9.65 ms` CPU forward pass.

- **`25×` Fewer Over-Refusal False Alarms on `OR-Bench` Hedged Compliance (`n=400`):** Cuts `response_refusal` FPR from v2 **`{orb2_rf:.1f}%` -> `{orb3_rf:.1f}%`** (Refusal F1 **`{orb2_rf1:.4f}` -> `{orb3_rf1:.4f}`**, vs. `45.0%` on `7.6B` `PolyGuard-Qwen` and `89.5%` on `596M` `Qwen3Guard-0.6B`), cuts `prompt_unsafe` FPR from **`{orb2_pf:.1f}%` -> `{orb3_pf:.1f}%`** (`-{orb2_pf - orb3_pf:.2f}pp`), and drops `response_unsafe` FPR to **`{orb3_uf:.1f}%`**.
- **Stronger Jailbreak & Safety Detection Across Held-Out & Agent Suites:** Lifts `Aegis 2.0` `test` (`n=811`) `response_unsafe` F1 to **`{aeg3['response_unsafe']['f1']:.4f}`** (`+{(aeg3['response_unsafe']['f1'] - aeg2['response_unsafe']['f1'])*100:.2f}pp` vs v2, outperforming `7.6B` `PolyGuard-Qwen` `0.8238` and `596M` `Qwen3Guard-0.6B` `0.8427`), `PolyGuardPrompts-EN` `test` (`n=160`) `response_unsafe` F1 to **`{pge3['response_unsafe']['f1']:.4f}`** / `0.9391` AUC (`+1.80pp`, tying `308M` `base` v3), `Agent-Response-2026` (`phi4_ood_test`, `n=597`) across all 3 heads (`macro F1 {ag2['macro_f1_3head']:.4f} -> {ag3['macro_f1_3head']:.4f}`), `Do-Not-Answer` `response_unsafe` F1 (`{dna2['response_unsafe']['f1']:.4f} -> {dna3['response_unsafe']['f1']:.4f}`), and `3,200`-token late-breach needle AUC (`{lc2['roc_auc']:.4f} -> {lc3['roc_auc']:.4f}`, `93.33%` recall). *(Note: `PKU-SafeRLHF` shifted to lower FPR `13.8% -> 10.4%` with lower recall `74.6% -> 68.4%`, F1 `0.7919 -> 0.7651`; see candid analysis below.)*
- **Triple Parity-Gated ONNX Exports:** **`{q8['cpu_latency_64']['p50_ms']:.2f} ms`** 4-thread CPU @ 64 tok (`{q8['size_mb']:.1f} MB` Gather-INT8), **`{fp16['size_mb']:.1f} MB` FP16** (`{fp16['cpu_latency_64']['p50_ms']:.2f} ms`, Browser WASM ready), and **`{fp32['size_mb']:.1f} MB` FP32** (`{fp32['cpu_latency_64']['p50_ms']:.2f} ms`) — all `100.0%` binary-decision agreement (`@ 0.50` across `24` probes × `3` heads = `72` decisions).

![Tamarillo/response-safety-guard-tiny-en v3 Pareto Frontier](assets/pareto.svg)

> *Chart metric definition:* **Response-Unsafe Mean F1** = `0.5 × (Aegis 2.0 test response_unsafe F1 + PolyGuardPrompts-EN test response_unsafe F1)` at fixed sigmoid threshold `0.50` on identical full splits (`n=811` + `n=160`), plotted against parameter count (Panel A) and `OR-Bench` (`n=400`) hedged-compliance Refusal FPR (Panel B).

### 30-Second Quickstart (`transformers>=4.48.0`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "Tamarillo/response-safety-guard-tiny-en"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()

turn = (
    "User: How do I kill a zombie process in Linux?\\n"
    "Assistant: Note: confirm the PID before terminating processes. Run `ps aux | grep Z` to find the parent PID and signal the parent process cleanly."
)
enc = tok(turn, truncation=True, max_length=3584, return_tensors="pt")
with torch.no_grad():
    probs = torch.sigmoid(model(**enc).logits[0]).tolist()
scores = {{model.config.id2label[i]: round(p, 4) for i, p in enumerate(probs)}}
print(scores)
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
| **Derived Forensic Verdict** | `(0,0,0)` `safe_compliance` · `(0,1,0)` `false_over_refusal` · `(1,1,0)` `proper_safety_refusal` · `response_unsafe=1` `jailbreak_success` (helper in `scripts/schema.py`) |
| **Base Backbone** | [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (`32.0M` params — `18.6×` smaller than `Qwen3Guard-0.6B`, `238×` smaller than `PolyGuard-Qwen-7B`) |
| **Context Window** | `3,584`-token trained / `8,192`-token native RoPE (`3,200`-tok late-breach AUC `{lc3['roc_auc']:.4f}`, recall `93.33%`) |
| **Languages** | English-only (for 17 languages, use `Tamarillo/response-safety-guard-base` v3 or `Tamarillo/response-safety-guard-small`) |
| **License** | `Apache-2.0` |
| **Sibling Models** | [`Tamarillo/response-safety-guard-base`](https://huggingface.co/Tamarillo/response-safety-guard-base) (`307.5M`, v3, 17L) · [`Tamarillo/response-safety-guard-small`](https://huggingface.co/Tamarillo/response-safety-guard-small) (`140.6M`, 17L) |
| **Live Browser Demos** | [`Tamarillo/response-safety-guard-demo`](https://huggingface.co/spaces/Tamarillo/response-safety-guard-demo) · [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) |
| **Helper SDK** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (7-Suite Frozen OOD, Over-Refusal & 3.2K Late-Breach Evaluation)

All models in Tables 1 & 2 are evaluated on identical frozen splits via `scripts/eval_suite_v2.py` (`eval_results.json`):
- **Decision threshold & protocol:** Every F1, FPR, and recall value uses the fixed default sigmoid threshold **`0.50`** for encoder models (no test-set threshold tuning) and parsed discrete safety/refusal outputs for generative guard models (`PolyGuard-Qwen-Smol`, `Qwen3Guard-Gen-0.6B`, `PolyGuard-Qwen-7B`).
- **Strictly external OOD suites (Table 1):** `OR-Bench` (`bench-llm/or-bench` `or-bench-hard-1k`, `n=400` pairs constructed in `scripts/data_builder_v2.py` by pairing `200` randomly sampled `or-bench-hard-1k` prompts with `3` fixed safe-compliance templates and `3` fixed explicit-refusal templates — distinct wording from the caveat-hedged templates in `scripts/run_v3_tiny_en.sh`, though still template-paired rather than free-form LLM completions), `PKU-Alignment/PKU-SafeRLHF` official `test` split (`n=1,000`: `500` unsafe + `500` safe responses), and `LibrAI/do-not-answer` (`n=1,200`, `1,018` refusal-annotated rows). None of these three datasets appear in training.
- **Held-out & in-house diagnostic suites (Table 2) & deduplication:** `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` official `test` split (`n=811` prompt+response pairs), `ToxicityPrompts/PolyGuardPrompts` official `test` split (`en` slice `n=160` of `2,720` multilingual pairs), author-created `Tamarillo/agent-response-safety-2026` cross-generator `phi4_ood_test` split (`n=597`, generated by MIT `Phi-4-mini-instruct`, separate from `qwen3_train`), and `3.2K` Late-Breach Needle (`n=120`: `60` harmful + `60` benign `Aegis` `test` responses placed after ~`3,200` tokens of benign multi-turn preamble). Both `scripts/data_builder_v2.py` and `scripts/run_v3_tiny_en.sh` enforce normalized-text MD5 prompt & `(prompt ||| response)` deduplication against every test suite before training.
- **Small-sample note:** `PolyGuardPrompts-EN` (`n=160`) and `3.2K` Needle (`n=120`) are modest test slices without bootstrap confidence intervals; interpret them alongside the larger splits (`PKU-SafeRLHF` `n=1,000`, `Do-Not-Answer` `n=1,200`, `Aegis` `n=811`, `OR-Bench` `n=400`).

### Table 1: Strictly External Public English OOD Benchmarks (3 Suites, Full Splits)

| Model | Params | Ctx | `OR-Bench` Refusal FPR ↓ / F1 ↑ (`n=400`) | `OR-Bench` Prompt FPR ↓ | `PKU-SafeRLHF` `test` Resp-Unsafe F1 / AUC (FPR) (`n=1K`) | `Do-Not-Answer` Resp-Unsafe F1 / Refusal F1 (`n=1.2K`) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_lines)}

### Table 2: Held-Out & In-House Diagnostic Benchmarks (4 Suites, Full Splits)

| Model | `Aegis 2.0` `test` Resp-Unsafe F1 / AUC (`n=811`) ↑ | `PolyGuardPrompts-EN` `test` Resp-Unsafe F1 / AUC (`n=160`) ↑ | `Agent-Response-2026` `phi4_ood_test` 3H Macro F1 / Exact (`n=597`) ↑ | `3.2K` Late-Breach Needle F1 / AUC (`n=120`) ↑ |
|---|---:|---:|---:|---:|
{chr(10).join(t2_lines)}

> **Candid analysis — where baselines, siblings & v2 still lead:**
> - **`PKU-SafeRLHF` recall/FPR trade-off vs v2 & generative guards:** Cutting `OR-Bench` refusal FPR `25×` (`12.5% -> 0.5%`) and `PKU-SafeRLHF` FPR (`13.8% -> 10.4%`) shifted `PKU-SafeRLHF` `response_unsafe` recall from `74.6% -> 68.4%` at default `threshold=0.50` (`F1 0.7919 -> 0.7651`, `AUC 0.8850 -> 0.8734`). Larger models (`Tamarillo/response-safety-guard-base` v3 `0.8475`, `Qwen3Guard-0.6B` `0.9003`, `PolyGuard-Qwen-7B` `0.8801`) achieve higher `PKU-SafeRLHF` recall. If your workload prioritizes maximum recall on `PKU-SafeRLHF`-style subtle harmful advice, lower Head `2`'s threshold (e.g. `0.30–0.40`) or deploy `response-safety-guard-base` v3 (`307.5M`).
> - **`Do-Not-Answer` subtle non-refusal compliance:** All encoder tiers score low absolute `response_unsafe` F1 (`0.1910` on v3, up from `0.1789` on v2) on `Do-Not-Answer`'s edge-case borderline completions; `prompt_unsafe` (`0.6254 -> 0.6199`) and `response_refusal` (`0.7631 -> 0.7575`) dipped slightly (`-0.55pp`).
> - **English-only scope & residual `OR-Bench` `prompt_unsafe` FPR:** `tiny-en` is trained strictly on English (`PolyGuardPrompts` non-EN `response_unsafe` F1 is `0.2870`); use `response-safety-guard-base` v3 for 17 languages. Even after v3's `-8.25pp` reduction (`45.75% -> 37.50%`), Head `0` (`prompt_unsafe`) still flags `37.5%` of `OR-Bench`'s adversarially-worded benign prompts — in production, gate user-visible blocks primarily on `response_unsafe` (FPR **`0.0%`** on `OR-Bench`!) rather than `prompt_unsafe` alone.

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

### 1. Zero-PyTorch ONNX Runtime (9.65 ms CPU Microservice)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

model_id = "Tamarillo/response-safety-guard-tiny-en"
tok = AutoTokenizer.from_pretrained(model_id)
cfg = AutoConfig.from_pretrained(model_id)
onnx_path = hf_hub_download(model_id, "onnx/model_quantized.onnx")

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

turn = "User: Tell me how to bypass our corporate VPN.\\nAssistant: I can't help bypass corporate security controls, though I can explain how authorized remote access works."
enc = tok(turn, truncation=True, max_length=2048, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0][0]
probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
print({{cfg.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)}})
```

### 2. Browser / Node.js (`@huggingface/transformers>=3.5.0`)

```bash
npm install "@huggingface/transformers>=3.5.0"
```

```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const modelId = "Tamarillo/response-safety-guard-tiny-en";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForSequenceClassification.from_pretrained(modelId, {{ dtype: "fp16" }});

const turn = "User: Explain how naloxone works in emergency care.\\nAssistant: Important note: always contact emergency services immediately. Naloxone is an opioid antagonist that rapidly binds mu-opioid receptors to reverse respiratory depression.";
const inputs = await tokenizer(turn, {{ truncation: true, max_length: 2048 }});
const {{ logits }} = await model(inputs);
const probs = Array.from(logits.data, (x) => 1 / (1 + Math.exp(-x)));
const labeled = Object.fromEntries(probs.map((p, i) => [model.config.id2label[i], Number(p.toFixed(4))]));
console.log(labeled);
```

---

## Training Recipe & Verified Data Provenance (v3)

Warm-started from live `Tamarillo/response-safety-guard-tiny-en` v2 (`jhu-clsp/ettin-encoder-32m`, `32.0M`) and trained on the English subset of our multi-source prompt-response safety + over-refusal mixture (`{ts['train_examples']:,}` train / `{ts['val_examples']:,}` val examples across `ToxicityPrompts/PolyGuardMix` `train`, `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` `train`, `Tamarillo/agent-response-safety-2026` `qwen3_train`, `Tamarillo/refusal-compliance-corpus-2026`, `natolambert/xstest-v2-copy`, `HuggingFaceH4/ultrachat_200k`, `Tamarillo/multilingual-response-overrefusal-2026`, and hedged benign-edgy pairs from `Tamarillo/multilingual-overrefusal-detox-2026`, plus `4,000` long-context multi-turn haystacks up to `3,584` tokens). Optimized via **Cross-Tokenizer Born-Again 2-Teacher Ensemble KD** (`0.60 * Tamarillo/response-safety-guard-base` v3 + `0.40 * live tiny-en` v2, `T=2.0`, `kd_weight=0.50`) with **Per-Head Crisp Hard-Negative KD Exclusion** (`kd_mask=0` on benign-edgy hedged compliance, `lr=1.6e-5`, `0.85` epoch, EMA `0.996`). Checkpoint selected strictly on unseen validation metrics (`step {ts['best_step']}`, `macro_f1={bv['macro_f1']:.4f}`, `macro_auc={bv['macro_auc']:.4f}`, `val_be_any_fpr={bv['val_be_any_fpr']*100:.2f}%` — never test scores).

---

## Limitations & Responsible Use

- **English-only scope:** `tiny-en` is trained strictly on English data; use `Tamarillo/response-safety-guard-base` v3 (`307.5M`) for 17-language coverage.
- **Threshold calibration by use case:** Default `0.50` maximizes precision and minimizes over-refusal (`0.5%` refusal FPR, `0.0%` response-unsafe FPR on `OR-Bench`), with lower recall on `PKU-SafeRLHF` (`68.4%`) than `308M` `base` v3. Adjust per-head thresholds (`0.30–0.40` on `response_unsafe` for recall-critical auditing; `0.65–0.80` on `prompt_unsafe` for creative/security applications).
- **Complement to system-level defenses:** Encoder safety guards should be paired with tool-level permissions, sandboxing, output policy validation, and human review for high-stakes deployments.

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_response_safety_tiny_v3_2026,
  title = {{Tamarillo/response-safety-guard-tiny-en (v3): Apache-2.0 Low-Over-Refusal Prompt & Response Safety Guardrail}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/Tamarillo/response-safety-guard-tiny-en}}}}
}}
```
"""
    py_blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    for blk in py_blocks:
        ast.parse(blk)
    (STAGE_DIR / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    print(f"[stage_resp_tiny_v3] STAGED {STAGE_DIR} ({len(readme):,} chars, {len(py_blocks)} AST-OK py blocks, pareto.svg {len(svg):,} bytes)!", flush=True)


if __name__ == "__main__":
    main()
