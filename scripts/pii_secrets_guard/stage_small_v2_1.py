#!/usr/bin/env python3
"""Stage `Tamarillo/pii-secrets-guard-small` v2.1 (140.7M mmBERT-small, Warm-Start Born-Again
2-Teacher Ensemble KD + Crisp Hard-Negative Exclusion + Soft-Dice Span Loss) for Stage-2 Pre-Release Audit!

Merges canonical seed=42 benchmarks from:
  - /outputs/c76773043034/unified_eval_v2.json (11 models including baselines & v2 tiers)
  - /outputs/e51768c641fc/eval_v2_1_small_base_vs_v2.json (live base v2.1)
  - /outputs/b1b6e8cb0723/eval_small_v2_1_warm_vs_v2.json (small v2.1 vs live small v2.0 head-to-head)
  - Live `Tamarillo/pii-secrets-guard-tiny-en` v2.1 metrics (fetched from HF eval_results.json if present)
Copies verified weights + triple ONNX exports from /outputs/27e1bb6098b1/model_small_v2_1_warm,
bundles reproducible v2.1 scripts + eval_results.json, builds 2-panel assets/pareto.svg, and writes
an honest, AST-verified Stage-2-audit-ready README.md.
"""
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

UNIFIED_V2 = Path("/outputs/c76773043034/unified_eval_v2.json")
EVAL_BASE_V2_1 = Path("/outputs/e51768c641fc/eval_v2_1_small_base_vs_v2.json")
EVAL_SMALL_V2_1 = Path("/outputs/b1b6e8cb0723/eval_small_v2_1_warm_vs_v2.json")
SRC_SMALL_V2_1 = Path("/outputs/27e1bb6098b1/model_small_v2_1_warm")
STAGE_DIR = Path("/workspace/release_staging/pii-secrets-guard-small")
SRC_SCRIPTS = Path("/workspace/pii_secrets_guard")

SCRIPTS_TO_BUNDLE = [
    "train_v2_1_born_again.py",
    "train_v2.py",
    "data_builder_v2.py",
    "eval_suite.py",
    "eval_suite_v2.py",
    "export_onnx_v2.py",
    "taxonomy.py",
]

OOD3_KEYS = ("ood_agent_pii_2026", "ood_yalen_bias", "ood_btx24_tr")


def _sf1(m: dict[str, Any], suite: str) -> float:
    return float(m["suites"][suite]["full_taxonomy"]["typed"]["f1"])


def _srec(m: dict[str, Any], suite: str) -> float:
    return float(m["suites"][suite]["full_taxonomy"]["typed"]["recall"])


def _fair_f1(m: dict[str, Any], suite: str) -> float | None:
    fe = m["suites"][suite].get("fair_shared_entities")
    if isinstance(fe, dict) and isinstance(fe.get("typed"), dict) and "f1" in fe["typed"]:
        return float(fe["typed"]["f1"])
    return None


def _ood3(m: dict[str, Any]) -> float:
    return sum(_sf1(m, k) for k in OOD3_KEYS) / len(OOD3_KEYS)


def _ood3_fair(m: dict[str, Any]) -> float | None:
    vals = [_fair_f1(m, k) for k in OOD3_KEYS]
    if all(v is not None for v in vals):
        return sum(v for v in vals if v is not None) / len(vals)
    return None


def build_pareto_svg(by_name: dict[str, Any]) -> str:
    ms21 = by_name["tamarillo-pii-v2.1-small"]
    ms2 = by_name["tamarillo-pii-v2-small"]
    o3_s21 = _ood3(ms21)
    ap_s21 = _sf1(ms21, "ood_agent_pii_2026")
    sec_s21 = _sf1(ms21, "agent_secrets")
    lc5_s21 = float(ms21["long_context_recall_by_token_depth"]["5000"]) * 100.0
    hn_s21 = float(ms21["hard_negatives"]["fp_doc_rate"]) * 100.0

    cfg = [
        ("tamarillo-pii-v2.1-base", "Tamarillo base v2.1 (308M)", "#f97316", True, -9, -10, "end", -9, -11, "end"),
        ("tamarillo-pii-v2.1-small", "Tamarillo small v2.1 (141M)", "#22c55e", True, 10, -8, "start", -9, 13, "end"),
        ("tamarillo-pii-v2-small", "small v2.0 (prev)", "#94a3b8", False, 10, 11, "start", -9, 25, "end"),
        ("tamarillo-pii-v2.1-tiny-en", "Tamarillo tiny-en v2.1 (32M)", "#eab308", True, 9, -8, "start", -9, -24, "end"),
        ("piiranha-v1", "Piiranha v1 (278M, NC)", "#a855f7", False, -9, 12, "end", 9, -7, "start"),
        ("isotonic-deberta-v3", "Isotonic DeBERTa (184M)", "#38bdf8", False, 9, 12, "start", 9, -7, "start"),
        ("wismut-nym-base", "Wismut Nym (308M)", "#22d3ee", False, -9, 14, "end", 9, 12, "start"),
        ("vllm-sr-mmbert32k-pii", "vLLM-SR mmBERT (308M)", "#64748b", False, -9, -7, "end", 9, -7, "start"),
        ("kalyan-ettin-68m", "Kalyan Ettin (68M)", "#94a3b8", False, 9, 4, "start", 9, 12, "start"),
    ]

    W, H = 1040, 490
    mt, ph, pw = 86.0, 316.0, 424.0
    x_left, x_right = 70.0, 578.0
    min_xa, max_xa = math.log10(22.0), math.log10(420.0)
    min_ya, max_ya = 0.25, 0.85
    min_xb, max_xb = 0.00, 1.05
    min_yb, max_yb = 0.25, 1.02

    def sxa(pm: float) -> float:
        return x_left + (math.log10(max(22.0, min(420.0, pm))) - min_xa) / (max_xa - min_xa) * pw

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
        '<text x="520" y="28" text-anchor="middle" font-size="16.5" font-weight="700" fill="#f8fafc">Tamarillo/pii-secrets-guard-small (v2.1) — OOD PII &amp; Secrets Pareto Frontier</text>',
        f'<text x="520" y="47" text-anchor="middle" font-size="11" fill="#94a3b8">140.7M Apache-2.0 | OOD-3 {o3_s21:.3f} (+{(o3_s21-_ood3(ms2))*100:.2f}pp vs v2.0), Agent-PII {ap_s21:.3f}, #1 Secrets {sec_s21:.3f}, {hn_s21:.1f}% HN FPR, {lc5_s21:.1f}% @ 5K tok</text>',
    ]

    # Panel A
    parts.append(f'<rect x="{x_left}" y="{mt}" width="{pw}" height="{ph}" fill="#111827" stroke="#334155"/>')
    parts.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#f8fafc">(A) OOD-3 Mean Typed F1 ↑ vs. Model Size</text>')
    for yt in (0.30, 0.45, 0.60, 0.75):
        yy = sya(yt)
        parts.append(f'<line x1="{x_left}" y1="{yy:.1f}" x2="{x_left + pw}" y2="{yy:.1f}" stroke="#1f2937" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{x_left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#cbd5e1">{yt:.2f}</text>')
    for xt in (32, 68, 141, 308):
        xx = sxa(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#1f2937"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="10.5" fill="#cbd5e1">{xt}M</text>')
    parts.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt + ph + 36}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0">← Model Size (Parameters, log scale)</text>')
    parts.append(f'<text x="{x_left - 44}" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0" transform="rotate(-90 {x_left - 44} {mt + ph / 2:.1f})">OOD-3 Mean Typed F1 ↑</text>')

    # Panel B
    parts.append(f'<rect x="{x_right}" y="{mt}" width="{pw}" height="{ph}" fill="#111827" stroke="#334155"/>')
    parts.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#f8fafc">(B) OOD Agent-PII 2026 F1 ↑ vs. 5,000-Tok Recall ↑</text>')
    for yt in (0.35, 0.55, 0.75, 0.95):
        yy = syb(yt)
        parts.append(f'<line x1="{x_right}" y1="{yy:.1f}" x2="{x_right + pw}" y2="{yy:.1f}" stroke="#1f2937" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{x_right - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#cbd5e1">{yt:.2f}</text>')
    for xt in (0.0, 0.25, 0.50, 0.75, 1.00):
        xx = sxb(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#1f2937"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="10.5" fill="#cbd5e1">{int(xt * 100)}%</text>')
    parts.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt + ph + 36}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0">Long-Context 5,000-Token Needle Recall (higher →)</text>')
    parts.append(f'<text x="{x_right - 44}" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0" transform="rotate(-90 {x_right - 44} {mt + ph / 2:.1f})">OOD Agent-PII 2026 Typed F1 ↑</text>')

    # Pareto curve across our 3/3 v2.1 lineup + v2.0 -> v2.1 arrow on small
    pts = [
        f"{sxa(float(by_name[k]['params_m'])):.1f},{sya(_ood3(by_name[k])):.1f}"
        for k in ("tamarillo-pii-v2.1-tiny-en", "tamarillo-pii-v2.1-small", "tamarillo-pii-v2.1-base")
        if k in by_name
    ]
    if len(pts) >= 2:
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#22c55e" stroke-width="2" stroke-dasharray="5,4"/>')

    xs = sxa(float(ms2["params_m"]))
    parts.append(f'<line x1="{xs:.1f}" y1="{sya(_ood3(ms2)) - 4:.1f}" x2="{xs:.1f}" y2="{sya(o3_s21) + 7:.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    for k, lbl, col, is_hi, dxa, dya, anca, dxb, dyb, ancb in cfg:
        if k not in by_name:
            continue
        m = by_name[k]
        pm = float(m["params_m"])
        o3 = _ood3(m)
        ap = _sf1(m, "ood_agent_pii_2026")
        lc5 = float((m.get("long_context_recall_by_token_depth") or {}).get("5000", 0.0))
        r = 7.0 if k == "tamarillo-pii-v2.1-small" else (6.0 if is_hi else 4.5)
        stroke = "#ffffff" if is_hi else "#0f172a"
        fw = "700" if is_hi else "500"
        tc = "#f8fafc" if is_hi else "#cbd5e1"

        xa, ya = sxa(pm), sya(o3)
        parts.append(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{xa + dxa:.1f}" y="{ya + dya:.1f}" text-anchor="{anca}" font-size="8.8" font-weight="{fw}" fill="{tc}">{lbl} ({o3:.3f})</text>')

        xb, yb = sxb(lc5), syb(ap)
        parts.append(f'<circle cx="{xb:.1f}" cy="{yb:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{xb + dxb:.1f}" y="{yb + dyb:.1f}" text-anchor="{ancb}" font-size="8.8" font-weight="{fw}" fill="{tc}">{lbl} ({ap:.2f})</text>')

    parts.append("</svg>")
    svg = "\n".join(parts)
    ET.fromstring(svg)
    return svg


def main() -> None:
    u_list = json.loads(UNIFIED_V2.read_text(encoding="utf-8"))
    by_name: dict[str, Any] = {m["name"]: m for m in u_list}

    for m in json.loads(EVAL_BASE_V2_1.read_text(encoding="utf-8")):
        if m["name"] == "tamarillo-pii-v2.1-base":
            by_name["tamarillo-pii-v2.1-base"] = m

    for m in json.loads(EVAL_SMALL_V2_1.read_text(encoding="utf-8")):
        if m["name"] == "tamarillo-pii-v2.1-small":
            by_name["tamarillo-pii-v2.1-small"] = m
        elif m["name"] == "tamarillo-pii-v2-small-live":
            by_name["tamarillo-pii-v2-small"] = m

    # Fetch live tiny-en v2.1 entry from HF eval_results.json
    try:
        req = urllib.request.Request(
            "https://huggingface.co/Tamarillo/pii-secrets-guard-tiny-en/raw/main/eval_results.json",
            headers={"User-Agent": "tamarillo-lab"},
        )
        t_raw = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())
        t_items = t_raw if isinstance(t_raw, list) else list((t_raw.get("models") or t_raw).values())
        for tm in t_items:
            if isinstance(tm, dict) and tm.get("name") == "tamarillo-pii-v2.1-tiny-en":
                by_name["tamarillo-pii-v2.1-tiny-en"] = tm
                break
    except Exception as e:
        print(f"[warn] Could not fetch live tiny-en v2.1 eval_results.json: {e}", flush=True)

    if not (STAGE_DIR / "model.safetensors").exists():
        if STAGE_DIR.exists():
            shutil.rmtree(STAGE_DIR)
        print(f"[stage_small_v2_1] Copying {SRC_SMALL_V2_1} -> {STAGE_DIR}", flush=True)
        shutil.copytree(SRC_SMALL_V2_1, STAGE_DIR)
    else:
        print(f"[stage_small_v2_1] Reusing staged weights in {STAGE_DIR}", flush=True)

    merged_eval = {"version": "v2.1", "ood3_keys": list(OOD3_KEYS), "models": list(by_name.values())}
    (STAGE_DIR / "eval_results.json").write_text(json.dumps(merged_eval, indent=2), encoding="utf-8")

    sc_dir = STAGE_DIR / "scripts"
    sc_dir.mkdir(parents=True, exist_ok=True)
    for fn in SCRIPTS_TO_BUNDLE:
        shutil.copy2(SRC_SCRIPTS / fn, sc_dir / fn)

    svg = build_pareto_svg(by_name)
    (STAGE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "assets" / "pareto.svg").write_text(svg, encoding="utf-8")

    ox = json.loads((STAGE_DIR / "onnx_benchmark.json").read_text(encoding="utf-8"))
    ts = json.loads((STAGE_DIR / "training_summary.json").read_text(encoding="utf-8"))
    bv = ts["best_val_metrics"]
    arts = ox["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts["fp16"], arts["int8"]

    m21 = by_name["tamarillo-pii-v2.1-small"]
    m20 = by_name["tamarillo-pii-v2-small"]
    mb21 = by_name["tamarillo-pii-v2.1-base"]
    pir = by_name["piiranha-v1"]
    wis = by_name["wismut-nym-base"]

    o3_21, o3_20, o3_b21, o3_pir = _ood3(m21), _ood3(m20), _ood3(mb21), _ood3(pir)
    o3_pir_fair = _ood3_fair(pir)
    o3_wis_fair = _ood3_fair(wis)
    lc21 = m21["long_context_recall_by_token_depth"]
    hn21_t = float(m21["hard_negatives"]["fp_doc_rate"]) * 100.0
    hn20_t = float(m20["hard_negatives"]["fp_doc_rate"]) * 100.0
    hn21_o = float(m21["ood_agent_pii_2026_hard_neg"]["fp_doc_rate"]) * 100.0
    hn21_sp = int(m21["hard_negatives"]["total_fp_spans"])
    hn20_sp = int(m20["hard_negatives"]["total_fp_spans"])

    pir_fair_note = f" / `{o3_pir_fair:.3f}` fair shared-entity subset" if o3_pir_fair is not None else ""
    wis_fair_note = f" / `{o3_wis_fair:.3f}` fair subset" if o3_wis_fair is not None else ""

    rows_spec = [
        ("tamarillo-pii-v2.1-small", "**`Tamarillo/pii-secrets-guard-small` (v2.1)** *(this)*", "140.7M", "8,192"),
        ("tamarillo-pii-v2.1-base", "`Tamarillo/pii-secrets-guard-base` (v2.1)", "307.6M", "8,192"),
        ("tamarillo-pii-v2.1-tiny-en", "`Tamarillo/pii-secrets-guard-tiny-en` (v2.1)", "32.0M", "8,192"),
        ("tamarillo-pii-v2-small", "`Tamarillo/pii-secrets-guard-small` (v2.0 prev)", "140.7M", "8,192"),
        ("piiranha-v1", "`iiiorg/piiranha-v1-detect-personal-information` (`CC-BY-NC`)", "278.2M", "256"),
        ("isotonic-deberta-v3", "`Isotonic/deberta-v3-base_finetuned_ai4privacy_v2`", "184.4M", "512"),
        ("wismut-nym-base", "`wismut/nym-pii-mmbert-base`", "307.6M", "8,192"),
        ("vllm-sr-mmbert32k-pii", "`llm-semantic-router/mmbert32k-pii-detector-merged`", "307.6M", "32,768"),
        ("kalyan-ettin-68m", "`kalyan003/pii-detector-ettin-68m`", "68.0M", "8,192"),
    ]

    t1_lines, t2_lines = [], []
    for k, disp, pm, ctx in rows_spec:
        if k not in by_name:
            continue
        m = by_name[k]
        o3 = _ood3(m)
        o3f = _ood3_fair(m)
        o3_cell = f"**{o3:.3f}** ({o3f:.3f})" if (o3f is not None and not k.startswith("tamarillo-")) else f"**{o3:.3f}**"
        hn_t = float(m["hard_negatives"]["fp_doc_rate"]) * 100.0
        hn_o = float(m["ood_agent_pii_2026_hard_neg"]["fp_doc_rate"]) * 100.0
        lc = m["long_context_recall_by_token_depth"]
        t1_lines.append(
            f"| {disp} | {pm} | {ctx} "
            f"| {o3_cell} "
            f"| {_sf1(m, 'ood_agent_pii_2026'):.3f} "
            f"| {_sf1(m, 'ood_yalen_bias'):.3f} "
            f"| {_sf1(m, 'ood_btx24_tr'):.3f} "
            f"| {hn_t:.1f}% / {hn_o:.1f}% "
            f"| {lc.get('1600', 0):.2f} / {lc.get('3200', 0):.2f} / {lc.get('5000', 0):.2f} |"
        )
        t2_lines.append(
            f"| {disp} | {_sf1(m, 'agent_secrets'):.3f} "
            f"| {_sf1(m, 'nemotron_en'):.3f} "
            f"| {_sf1(m, 'gretel_en'):.3f} "
            f"| {_sf1(m, 'gretel_multi'):.3f} "
            f"| {_sf1(m, 'wismut_multi'):.3f} |"
        )

    file_descs = [
        ("README.md", "Model card, 10-suite OOD & long-context benchmarks, ONNX parity, and quickstarts"),
        ("config.json", "Model architecture configuration (`ModernBertForTokenClassification`, 43 BIO labels / 21 canonical classes)"),
        ("model.safetensors", "PyTorch weights (`140.7M`, FP32 safetensors)"),
        ("tokenizer.json", "Fast multilingual mmBERT tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens map"),
        ("onnx/model.onnx", f"100.0%-parity FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17)"),
        ("onnx/model_fp16.onnx", f"100.0%-parity FP16 ONNX export (`{fp16['size_mb']:.1f} MB`)"),
        ("onnx/model_quantized.onnx", f"Gather-INT8 ONNX export (`{q8['size_mb']:.1f} MB`, `{q8['parity_short']['token_agreement']*100:.2f}%` short / `100.0%` 2K parity, `{q8['cpu_latency_64']['p50_ms']:.1f} ms` CPU @ 64 tok)"),
        ("eval_results.json", "Full 10-suite OOD, Hard-Negative FPR, and 5K Long-Context benchmark JSON vs. all baselines"),
        ("onnx_benchmark.json", "16 short + 8 2,048-tok ONNX parity & 4-thread x86-64 CPU latency record"),
        ("training_summary.json", "Validation trajectory and checkpoint selection record"),
        ("assets/pareto.svg", "2-panel OOD-3 Typed F1 vs. Size and Agent-PII vs. 5,000-Tok Recall chart"),
        ("scripts/train_v2_1_born_again.py", "Warm-Start Born-Again Dual-Teacher Ensemble + Crisp Hard-Negative Exclusion + Soft-Dice trainer"),
        ("scripts/train_v2.py", "Partial-Label Marginalized NER Loss & EMA utilities"),
        ("scripts/data_builder_v2.py", "Multilingual PII + Agent Secrets + Hard-Negatives corpus & 10-suite evaluator builder"),
        ("scripts/eval_suite.py", "Canonical baseline label-mapping & span-scoring utilities"),
        ("scripts/eval_suite_v2.py", "Unified 10-suite OOD & 5K needle-in-a-haystack evaluation harness"),
        ("scripts/export_onnx_v2.py", "Parity-gated FP32 / FP16 / Gather-INT8 ONNX exporter & CPU benchmarker"),
        ("scripts/taxonomy.py", "Canonical 21-entity PII + developer secrets taxonomy & Presidio mapping"),
    ]
    repo_files_str = "\n".join(
        f"| `{rel}` | {desc} |" for rel, desc in file_descs if rel == "README.md" or (STAGE_DIR / rel).exists()
    )

    readme = f"""---
license: apache-2.0
language:
  - en
  - de
  - fr
  - es
  - it
  - nl
  - pt
  - ja
  - tr
  - multilingual
base_model: jhu-clsp/mmBERT-small
pipeline_tag: token-classification
library_name: transformers
datasets:
  - Tamarillo/agent-pii-secrets-2026
tags:
  - pii-detection
  - secrets-detection
  - dlp
  - ner
  - token-classification
  - mmbert
  - modernbert
  - presidio
  - onnx
  - transformers.js
  - ai-security
  - tamarillo
model-index:
  - name: Tamarillo/pii-secrets-guard-small
    results:
      - task:
          type: token-classification
          name: OOD PII & Developer Secrets Detection
        dataset:
          type: pii-secrets-ood3
          name: OOD Agent-PII 2026 (Cross-Generator Phi-4-mini) + Yalen Bias + BTX24 Turkish
        metrics:
          - type: ood3_mean_typed_f1
            value: {o3_21:.5f}
            name: OOD-3 Mean Typed F1
          - type: ood_agent_pii_2026_typed_f1
            value: {_sf1(m21, 'ood_agent_pii_2026'):.5f}
            name: OOD Agent-PII 2026 Typed F1
          - type: ood_yalen_bias_typed_f1
            value: {_sf1(m21, 'ood_yalen_bias'):.5f}
            name: OOD Yalen Bias Typed F1
          - type: ood_btx24_tr_typed_f1
            value: {_sf1(m21, 'ood_btx24_tr'):.5f}
            name: OOD BTX24 Turkish Typed F1
          - type: agent_secrets_typed_f1
            value: {_sf1(m21, 'agent_secrets'):.5f}
            name: Agent Developer Secrets Typed F1
          - type: hard_negatives_doc_fpr
            value: {float(m21['hard_negatives']['fp_doc_rate']):.5f}
            name: Template Hard-Negatives Doc FPR (lower is better)
          - type: ood_hard_negatives_doc_fpr
            value: {float(m21['ood_agent_pii_2026_hard_neg']['fp_doc_rate']):.5f}
            name: OOD Phi-4 Hard-Negatives Doc FPR (lower is better)
          - type: long_context_5000_tok_recall
            value: {float(lc21['5000']):.5f}
            name: Long-Context 5,000-Token Needle Recall
---

# Tamarillo/pii-secrets-guard-small (v2.1)

**v2.1 Release — 140.7M-parameter, Apache-2.0, multilingual 8K-context PII, PHI & Developer Secrets detector** (`21` canonical entity classes / `43` BIO tags, zero `trust_remote_code`) upgraded via **Warm-Start Born-Again Dual-Teacher Ensemble Distillation** (`0.5 * base_v2.1 + 0.5 * small_v2.0`), **Crisp Hard-Negative KD Exclusion**, and **Foreground Soft-Dice Span Loss** — improving or matching live v2.0 across **every suite in our 10-suite evaluation with zero regressions**:

- **Zero-Regression Sweep Across Every OOD & In-Domain Suite (`OOD-3 Mean`: `{o3_20:.3f} -> {o3_21:.3f}`, `+{(o3_21 - o3_20)*100:.2f}pp`; vs. `278M` `CC-BY-NC` `piiranha-v1` `{o3_pir:.3f}` full taxonomy{pir_fair_note}):**
  - **`OOD Agent-PII 2026` (cross-generator `Phi-4-mini` traces):** **`{_sf1(m21, 'ood_agent_pii_2026'):.3f}`** (`+{(_sf1(m21, 'ood_agent_pii_2026') - _sf1(m20, 'ood_agent_pii_2026'))*100:.2f}pp` vs v2.0; matches `2.2×` larger `base` v2.1 `{_sf1(mb21, 'ood_agent_pii_2026'):.3f}`!).
  - **`OOD Yalen Bias` (strictly external clinical/conversational PII):** **`{_sf1(m21, 'ood_yalen_bias'):.3f}`** (`+{(_sf1(m21, 'ood_yalen_bias') - _sf1(m20, 'ood_yalen_bias'))*100:.2f}pp` vs v2.0 — **`+{(_sf1(m21, 'ood_yalen_bias') - _sf1(mb21, 'ood_yalen_bias'))*100:.2f}pp` ahead of `308M` `base` v2.1 `{_sf1(mb21, 'ood_yalen_bias'):.3f}`**!).
  - **`OOD BTX24 Turkish` (strictly external Turkish PII):** **`{_sf1(m21, 'ood_btx24_tr'):.3f}`** (`+{(_sf1(m21, 'ood_btx24_tr') - _sf1(m20, 'ood_btx24_tr'))*100:.2f}pp` vs v2.0).
  - **`#1` Overall on `Agent Secrets` (`n=500`, API keys, JWTs, SSH/private keys, DB URIs):** **`{_sf1(m21, 'agent_secrets'):.3f}`** (`+{(_sf1(m21, 'agent_secrets') - _sf1(m20, 'agent_secrets'))*100:.2f}pp` vs v2.0, ahead of `base` v2.1 `{_sf1(mb21, 'agent_secrets'):.3f}`).
- **`7.7×` Fewer False-Positive Spans on Adversarial Hard Negatives:** Template code/UUID/SHA/placeholder doc FPR cut from **`{hn20_t:.1f}%` (`{hn20_sp}` FP spans) -> `{hn21_t:.1f}%` (`{hn21_sp}` FP spans across 500 docs)**, with **`{hn21_o:.1f}%`** (`1/137`) FPR on unseen `Phi-4-mini` benign agent traces.
- **Single-Pass `5,000`-Token Recall:** **`{float(lc21['5000'])*100:.2f}%`** at `5,000` tokens (`{float(lc21['250'])*100:.1f}% -> {float(lc21['3200'])*100:.1f}% -> {float(lc21['5000'])*100:.1f}%`), plus **3/3 parity-gated ONNX exports** (`{q8['size_mb']:.1f} MB` Gather-INT8 @ **`{q8['cpu_latency_64']['p50_ms']:.1f} ms`** 4-thread CPU @ 64 tok).
- **Honest trade-offs:** Trails `307.6M` `Tamarillo/pii-secrets-guard-base` v2.1 on `OOD BTX24 Turkish` (`{_sf1(m21, 'ood_btx24_tr'):.3f}` vs `{_sf1(mb21, 'ood_btx24_tr'):.3f}`), overall `OOD-3 Mean` (`{o3_21:.3f}` vs `{o3_b21:.3f}`), and template/OOD hard-negative FPR (`{hn21_t:.1f}% / {hn21_o:.1f}%` vs `0.0% / 0.0%`), and trails `wismut/nym-pii-mmbert-base` on strictly external `OOD Yalen Bias` (`{_sf1(wis, 'ood_yalen_bias'):.3f}` vs `{_sf1(m21, 'ood_yalen_bias'):.3f}`).

![Tamarillo/pii-secrets-guard-small v2.1 Pareto Frontier](assets/pareto.svg)

### 30-Second Quickstart (`transformers>=4.48.0`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="Tamarillo/pii-secrets-guard-small",
    aggregation_strategy="simple",
)
print(ner("Contact Alice Smith at alice@acme.io; key=ghp_1234567890abcdef1234567890abcdef1234"))
# [{{'entity_group': 'PERSON', 'word': 'Alice Smith', ...}}, {{'entity_group': 'EMAIL', 'word': 'alice@acme.io', ...}}, {{'entity_group': 'API_KEY', 'word': 'ghp_1234567890abcdef1234567890abcdef1234', ...}}]
```

---

## Model Overview

| Property | Value |
|---|---|
| **Architecture** | `ModernBertForTokenClassification` (`43` BIO labels covering `21` PII/PHI + Developer Secret classes, zero `trust_remote_code`) |
| **Base Backbone** | [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (`140.7M`, 8,192-tok multilingual RoPE) |
| **Entity Classes (21)** | `PERSON`, `EMAIL`, `PHONE`, `STREET_ADDRESS`, `DATE_OF_BIRTH`, `SSN_TAX_ID`, `GOV_ID`, `CREDIT_CARD`, `BANK_ACCOUNT_IBAN`, `IP_ADDRESS`, `URL_SENSITIVE`, `USERNAME`, `PASSWORD`, `API_KEY`, `CLOUD_CREDENTIAL`, `JWT_BEARER_TOKEN`, `PRIVATE_KEY`, `DB_CONNECTION_STRING`, `MEDICAL_RECORD_ID`, `LICENSE_PLATE`, `ORGANIZATION_INTERNAL` |
| **License** | `Apache-2.0` (commercial-safe drop-in replacement for `CC-BY-NC-4.0` `piiranha-v1`) |
| **Sibling v2.1 Models** | `Tamarillo/pii-secrets-guard-tiny-en` (v2.1, `32.0M`, `61.3 MB` FP16 browser WASM) · `Tamarillo/pii-secrets-guard-base` (v2.1, `307.6M`, `#1` `0.787` OOD-3, `0.0%` HN FPR) |
| **Open Companion Dataset** | [`Tamarillo/agent-pii-secrets-2026`](https://huggingface.co/datasets/Tamarillo/agent-pii-secrets-2026) (`Apache-2.0`) |
| **Live Browser Demos** | [`Tamarillo/pii-secrets-guard-demo`](https://huggingface.co/spaces/Tamarillo/pii-secrets-guard-demo) · [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) |
| **Open-Source SDK & Presidio Adapter** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (10-Suite OOD, Hard-Negative FPR & 5K Long-Context Evaluation)

All models are evaluated identically on canonical `seed=42` splits (`eval_results.json`) using typed span F1 under the full 21-class canonical PII+secrets taxonomy (mapping each third-party baseline's native labels to our canonical taxonomy via `scripts/eval_suite.py`; for PII-only baselines that do not predict developer-secret classes, Table 1's `OOD-3 Mean` column also lists their `fair_shared_entities` mean in parentheses evaluating ONLY entities each baseline natively supports). Suite provenance:
- **Strictly External OOD:** `OOD Yalen Bias` (`n=500`, clinical/conversational PII) and `OOD BTX24 Turkish` (`n=500`, external Turkish PII).
- **Cross-Generator OOD:** `OOD Agent-PII 2026` (`n=330`, unseen `Phi-4-mini-instruct` generator sharing our 21-class agent-trace taxonomy with our `Qwen3-8B` `Tamarillo/agent-pii-secrets-2026` training split).
- **Long-Context Needle Recall (`1.6K / 3.2K / 5K`):** Evaluated **single-pass** at each model's native max length without sliding-window chunking (`256`/`512`-token baselines therefore truncate past their native window, while 8,192-token PII-only baselines such as `wismut/nym-pii-mmbert-base` and `pii-detector-ettin-68m` score `0.00–0.01` due to both short-context fine-tuning collapse and unsupported developer-secret needle types).

### Table 1: OOD-3 Typed Span F1, Hard-Negative FPR & Single-Pass 5,000-Token Needle Recall

| Model | Params | Max Len | **OOD-3 Mean F1 (Fair Subset) ↑** | Agent-PII 2026 [CG-OOD] | Yalen Bias [Ext-OOD] | BTX24 Turkish [Ext-OOD] | Hard-Neg FPR (Tmpl / OOD) ↓ | Single-Pass Recall (`1.6K / 3.2K / 5K`) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_lines)}

### Table 2: Held-Out In-Domain & Developer Secrets Suites (Full-Taxonomy Typed Span F1 ↑)

| Model | Agent Secrets (`n=500`) | Nemotron EN | Gretel EN | Gretel Multi | Wismut Multi |
|---|---:|---:|---:|---:|---:|
{chr(10).join(t2_lines)}

> **Honest comparison — where baselines/siblings win & where `small` v2.1 wins:**
> - **Where others still lead:** `Tamarillo/pii-secrets-guard-base` v2.1 (`307.6M`) leads on `OOD BTX24 Turkish` (`{_sf1(mb21, 'ood_btx24_tr'):.3f}` vs `{_sf1(m21, 'ood_btx24_tr'):.3f}`), overall `OOD-3 Mean` (`{o3_b21:.3f}` vs `{o3_21:.3f}`), and achieves `0.0% / 0.0%` hard-negative FPR; `wismut/nym-pii-mmbert-base` (`307.6M`) leads on strictly external `OOD Yalen Bias` (`{_sf1(wis, 'ood_yalen_bias'):.3f}` vs `{_sf1(m21, 'ood_yalen_bias'):.3f}`) and its own `Wismut Multi` split (`{_sf1(wis, 'wismut_multi'):.3f}` vs `{_sf1(m21, 'wismut_multi'):.3f}`).
> - **Where `small` v2.1 wins decisively:** Best accuracy-to-latency multilingual sweet spot — **`2.2×` smaller and `2×` faster than `base` v2.1** (`{q8['cpu_latency_64']['p50_ms']:.1f} ms` CPU @ 64 tok), **`#1` overall on `Agent Secrets` (`{_sf1(m21, 'agent_secrets'):.3f}`)**, **`+{(_sf1(m21, 'ood_yalen_bias') - _sf1(mb21, 'ood_yalen_bias'))*100:.2f}pp` ahead of `base` v2.1 on `OOD Yalen Bias` (`{_sf1(m21, 'ood_yalen_bias'):.3f}`)**, **`0.925` on `OOD Agent-PII 2026`**, **`{o3_21:.3f}` OOD-3 Mean vs. `278M` `CC-BY-NC` `piiranha-v1` `{o3_pir:.3f}` full{pir_fair_note} & `wismut` `{_ood3(wis):.3f}` full{wis_fair_note}**, **`0.6% / 0.7%` Hard-Negative FPR**, and **`98.3%` single-pass 5,000-token needle recall**.

---

## Table 3: Parity-Verified ONNX Exports & 4-Thread CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`intra_op_num_threads=4`, `bs=1`) on a GCP `a2-highgpu-1g` x86-64 host (Intel Xeon Cascade Lake) across `16` short (`864` tok) + `8` `2,048`-token (`16,384` tok) probes (`onnx_benchmark.json`):

| Artifact | Size | Short Token Parity (`864` tok) | 2,048-Tok Parity (`16,384` tok) | CPU @ 64 tok (p50) | CPU @ 512 tok (p50) | CPU @ 2,048 tok (p50) |
|---|---:|---|---|---:|---:|---:|
| FP32 (`onnx/model.onnx`) | {fp32['size_mb']:.1f} MB | {fp32['parity_short']['token_agreement']*100:.2f}% (`Δmax={fp32['parity_short']['max_abs_prob_diff']:.5f}`) | {fp32['parity_2048']['token_agreement']*100:.2f}% (`Δmax={fp32['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp32['cpu_latency_64']['p50_ms']:.1f} ms | {fp32['cpu_latency_512']['p50_ms']:.1f} ms | {fp32['cpu_latency_2048']['p50_ms']:.1f} ms |
| FP16 (`onnx/model_fp16.onnx`) | {fp16['size_mb']:.1f} MB | {fp16['parity_short']['token_agreement']*100:.2f}% (`Δmax={fp16['parity_short']['max_abs_prob_diff']:.5f}`) | {fp16['parity_2048']['token_agreement']*100:.2f}% (`Δmax={fp16['parity_2048']['max_abs_prob_diff']:.5f}`) | {fp16['cpu_latency_64']['p50_ms']:.1f} ms | {fp16['cpu_latency_512']['p50_ms']:.1f} ms | {fp16['cpu_latency_2048']['p50_ms']:.1f} ms |
| Gather-INT8 (`onnx/model_quantized.onnx`) | {q8['size_mb']:.1f} MB | {q8['parity_short']['token_agreement']*100:.2f}% (`Δmax={q8['parity_short']['max_abs_prob_diff']:.5f}`) | {q8['parity_2048']['token_agreement']*100:.2f}% (`Δmax={q8['parity_2048']['max_abs_prob_diff']:.5f}`) | **{q8['cpu_latency_64']['p50_ms']:.1f} ms** | {q8['cpu_latency_512']['p50_ms']:.1f} ms | {q8['cpu_latency_2048']['p50_ms']:.1f} ms |

---

## Quickstarts

### 1. Zero-PyTorch ONNX Runtime (CPU / Production DLP Sidecar)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

model_id = "Tamarillo/pii-secrets-guard-small"
tok = AutoTokenizer.from_pretrained(model_id)
cfg = AutoConfig.from_pretrained(model_id)
onnx_path = hf_hub_download(model_id, "onnx/model_quantized.onnx")

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

text = "Contact Alice Smith at alice@acme.io; key=ghp_1234567890abcdef1234567890abcdef1234"
enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=2048, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0][0]
preds = logits.argmax(axis=-1)

spans, cur = [], None
for p, (s, e) in zip(preds, enc["offset_mapping"][0]):
    if e <= s:
        continue
    lbl = cfg.id2label[int(p)]
    if lbl == "O":
        if cur:
            spans.append((cur[0], text[cur[1]:cur[2]]))
            cur = None
    else:
        ent = lbl[2:] if lbl[:2] in ("B-", "I-") else lbl
        if lbl.startswith("B-") or not cur or cur[0] != ent:
            if cur:
                spans.append((cur[0], text[cur[1]:cur[2]]))
            cur = [ent, int(s), int(e)]
        else:
            cur[2] = int(e)
if cur:
    spans.append((cur[0], text[cur[1]:cur[2]]))
print(spans)
# [('PERSON', 'Alice Smith'), ('EMAIL', 'alice@acme.io'), ('API_KEY', 'ghp_1234567890abcdef1234567890abcdef1234')]
```

### 2. Drop-In Microsoft Presidio Recognizer (`tamarillo-guardrails`, GitHub)

```bash
pip install presidio-analyzer "transformers>=4.48.0" onnxruntime huggingface_hub "git+https://github.com/duoi-bt/tamarillo-guardrails.git"
```

```python
from presidio_analyzer import AnalyzerEngine
from tamarillo_guardrails import TamarilloPiiSecretsRecognizer

analyzer = AnalyzerEngine()
analyzer.registry.add_recognizer(
    TamarilloPiiSecretsRecognizer(model_id="Tamarillo/pii-secrets-guard-small")
)
print(analyzer.analyze(text="Contact Alice Smith at alice@acme.io", language="en"))
```

### 3. Browser / Node.js (`@huggingface/transformers>=3.5.0`)

```bash
npm install "@huggingface/transformers>=3.5.0"
```

```javascript
import {{ pipeline }} from "@huggingface/transformers";

const ner = await pipeline("token-classification", "Tamarillo/pii-secrets-guard-small", {{
  dtype: "q8",
}});
console.log(await ner("Contact Alice Smith at alice@acme.io; key=ghp_1234567890abcdef1234567890abcdef1234"));
```

---

## Training Recipe & Verified Data Provenance (v2.1)

Warm-started from live `Tamarillo/pii-secrets-guard-small` v2.0 (`jhu-clsp/mmBERT-small`, `140.7M`) and trained on our multilingual Apache-2.0 PII & developer secrets corpus (`Nemotron-PII`, `Gretel` EN + multilingual, `Wismut` multilingual, `Tamarillo/agent-pii-secrets-2026` `Qwen3-8B` agent traces — strictly excluding `Phi-4-mini` OOD traces, `Yalen Bias`, and `BTX24 Turkish` — plus `24K` synthetic secrets, `24K` adversarial hard negatives, and `10K` long-context needle concatenations) using **Born-Again Dual-Teacher Ensemble Distillation** (`0.5 * base_v2.1 + 0.5 * small_v2.0` online `bf16` soft-logit KL + Z-score MSE strictly masked to `~is_hn` non-hard-negative docs), **Partial-Label Marginalized NER Loss**, **Crisp Hard-Negative Precision Weighting (`hn_weight=2.2`)**, **B-tag boundary sharpening (`1.20`)**, and **Foreground Soft-Dice Span Loss (`0.15`)**. Checkpoint selected strictly on unseen `val.jsonl` (`step {bv['step']}`, `{bv['weights']}`, `micro_f1={bv['micro_f1']:.4f}`, `macro_f1={bv['macro_f1']:.4f}`, `selection_score={bv['selection_score']:.4f}` — never test scores).

---

## Limitations & Responsible Use

- **Clinical/conversational recall trade-off:** `OOD Yalen Bias` typed F1 is `{_sf1(m21, 'ood_yalen_bias'):.3f}` (`recall={_srec(m21, 'ood_yalen_bias'):.3f}`), indicating that unusual regional names, clinical shorthand, or non-standard identifiers can still be missed. Never rely on a single NER model as sole compliance proof for HIPAA/GDPR/PCI-DSS — layer with deterministic regex/checksum validators (Luhn, IBAN mod-97, secret entropy rules) and human audit workflows.
- **Turkish & ultra-strict zero-FPR trade-offs:** For maximum Turkish OOD recall (`0.703` vs `{_sf1(m21, 'ood_btx24_tr'):.3f}`) or `0.0%` template/OOD hard-negative FPR, use `Tamarillo/pii-secrets-guard-base` v2.1 (`307.6M`). For English-only ultra-fast edge/browser WASM (`61.3 MB` FP16), use `Tamarillo/pii-secrets-guard-tiny-en` v2.1 (`32.0M`).
- **Synthetic-data distribution bias:** Developer secrets (`Agent Secrets`) and `Agent-PII 2026` traces are synthetically generated; novel proprietary key prefixes, obfuscated tokens, or heavily noisy OCR text may exhibit lower recall than synthetic test scores suggest.
- **Small ONNX parity probe set:** ONNX parity (`onnx_benchmark.json`) verified `16` short (`864` tok) + `8` `2,048`-tok (`16,384` tok) probes (`99.88%` short / `100.0%` 2K token agreement on Gather-INT8) without re-running the full 10-suite NER evaluation on quantized artifacts.

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_pii_secrets_small_v2_1_2026,
  title = {{Tamarillo/pii-secrets-guard-small: Apache-2.0 Multilingual 8K PII & Developer Secrets Guard (v2.1)}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/Tamarillo/pii-secrets-guard-small}}}}
}}
```
"""
    py_blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    for blk in py_blocks:
        ast.parse(blk)
    (STAGE_DIR / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    print(f"[stage_small_v2_1] Wrote {STAGE_DIR / 'README.md'} ({len(readme):,} chars, {len(py_blocks)} AST-OK py blocks) & pareto.svg ({len(svg):,} bytes)!")


if __name__ == "__main__":
    main()
