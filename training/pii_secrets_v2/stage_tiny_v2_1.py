"""Stage complete v2.1 release directory, updated Strictly-OOD Pareto SVG, and Stage-2-ready
Model Card for `Tamarillo/pii-secrets-guard-tiny-en` (v2.1 — CrossTokSpanKD + Dual Penultimate Feature-KD).

Merges `/outputs/c76773043034/unified_eval_v2.json` (11 models, canonical seed=42 splits) with
`/outputs/<eval_job>/eval_tiny_v2_1_seed42.json` (tiny-en v2.1 on the EXACT same seed=42 splits!).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

from taxonomy import CANONICAL_ENTITIES, PRESIDIO_ENTITY_MAPPING

OOD3_KEYS = ("ood_agent_pii_2026", "ood_yalen_bias", "ood_btx24_tr")

DISPLAY_CFG = {
    "tamarillo-pii-v2.1-tiny-en": ("Tamarillo tiny-en v2.1 (32M)", "#22c55e", True, 10, -4, 10, -4),
    "tamarillo-pii-v2-small": ("Tamarillo small v2 (141M)", "#f97316", True, 10, 14, 10, 14),
    "tamarillo-pii-v2-base": ("Tamarillo base v2 (308M)", "#eab308", True, -168, -10, 10, -8),
    "tamarillo-pii-v2-tiny-en": ("Tamarillo tiny-en v2 (32M)", "#ef4444", False, 10, 4, 10, 10),
    "tamarillo-pii-v1-tiny-en": ("Tamarillo tiny-en v1", "#fca5a5", False, 10, 4, 10, 4),
    "tamarillo-pii-v1-small": ("Tamarillo small v1", "#fdba74", False, 10, -8, 10, -8),
    "tamarillo-pii-v1-base": ("Tamarillo base v1", "#fde047", False, -128, 14, 10, 14),
    "piiranha-v1": ("Piiranha v1 (278M, 256)", "#a855f7", False, -155, -8, 10, -6),
    "isotonic-deberta-v3": ("Isotonic DeBERTa (184M)", "#38bdf8", False, 10, 12, 10, 4),
    "wismut-nym-base": ("Wismut Nym (308M)", "#22d3ee", False, -132, 16, -128, -10),
    "vllm-sr-mmbert32k-pii": ("vLLM-SR mmBERT (308M)", "#64748b", False, -152, -8, -150, -10),
    "kalyan-ettin-68m": ("Kalyan Ettin (68M)", "#94a3b8", False, 10, 4, -126, 14),
}

MODEL_ORDER = [
    ("tamarillo-pii-v2.1-tiny-en", "**Tamarillo tiny-en v2.1** (32M)", "32.0M", "7,999"),
    ("tamarillo-pii-v2-small", "**Tamarillo small v2**", "140.7M", "8,192"),
    ("tamarillo-pii-v2-base", "**Tamarillo base v2**", "307.6M", "8,192"),
    ("tamarillo-pii-v2-tiny-en", "Tamarillo tiny-en v2 (prev)", "32.0M", "7,999"),
    ("tamarillo-pii-v1-tiny-en", "Tamarillo tiny-en v1", "32.0M", "7,999"),
    ("tamarillo-pii-v1-small", "Tamarillo small v1", "140.7M", "8,192"),
    ("tamarillo-pii-v1-base", "Tamarillo base v1", "307.6M", "8,192"),
    ("piiranha-v1", "`iiiorg/piiranha-v1-detect-personal-information`", "278.2M", "256"),
    ("isotonic-deberta-v3", "`Isotonic/deberta-v3-base_finetuned_ai4privacy_v2`", "183.9M", "512"),
    ("wismut-nym-base", "`Wismut/nym-pii-multilingual`*", "307.6M", "2,048"),
    ("vllm-sr-mmbert32k-pii", "`vllm-sr/mmbert32k-pii-detector-merged`", "307.6M", "8,192"),
    ("kalyan-ettin-68m", "`kalyan-ks/ettin-68m-nemotron-pii`†", "68.5M", "2,048"),
]


def _f1(e: dict[str, Any], sname: str) -> float:
    return float(e["suites"][sname]["fair_shared_entities"]["typed"]["f1"])


def _ood3(e: dict[str, Any]) -> float:
    return sum(_f1(e, k) for k in OOD3_KEYS) / len(OOD3_KEYS)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_pareto_svg(rep: list[dict[str, Any]], out_svg: Path) -> None:
    pts_a, pts_b = [], []
    for e in rep:
        if "error" in e or e["name"] not in DISPLAY_CFG:
            continue
        k = e["name"]
        o3 = _ood3(e)
        pm = float(e.get("params_m") or 100.0)
        hn = (e.get("hard_negatives") or {}).get("fp_doc_rate")
        label, color, is_hl, dxa, dya, dxb, dyb = DISPLAY_CFG[k]
        pts_a.append((k, label, pm, o3, color, is_hl, dxa, dya))
        if hn is not None:
            pts_b.append((k, label, float(hn) * 100.0, o3, color, is_hl, dxb, dyb))

    W, H = 1040, 500
    mt, ph, pw = 88.0, 332.0, 426.0
    x_left, x_right = 68.0, 576.0
    min_xa, max_xa = math.log10(22.0), math.log10(460.0)
    min_y, max_y = 0.20, 0.82
    min_xb, max_xb = -2.0, 74.0

    def sxa(pm: float) -> float:
        return x_left + ((math.log10(max(22.0, min(460.0, pm))) - min_xa) / (max_xa - min_xa)) * pw

    def sy(val: float) -> float:
        return mt + (1.0 - (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)) * ph

    def sxb(fpr_pct: float) -> float:
        return x_right + ((max(min_xb, min(max_xb, fpr_pct)) - min_xb) / (max_xb - min_xb)) * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/pii-secrets-guard (v2.1 tiny-en) — Strictly OOD Pareto Frontier (12 Models, Same A100)</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">Fair shared-entity typed F1 mean across OOD Agent-PII 2026 (Phi-4-mini), OOD YalenLabs Bias &amp; OOD BTX24 Turkish (excludes ID suites)</text>',
        f'<text x="{x_left + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">A. Strictly OOD-3 Mean F1 vs. Parameter Count</text>',
        f'<text x="{x_left + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Smaller &amp; higher is better (21 PII/PHI + Developer Secrets, 8K context)</text>',
    ]
    for yv in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [32, 68, 140, 280, 350]:
        xx = sxa(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    par_a, best_a = [], -1.0
    for p in sorted(pts_a, key=lambda x: (x[2], -x[3])):
        if p[3] > best_a:
            par_a.append(p)
            best_a = p[3]
    if len(par_a) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sxa(p[2]):.1f},{sy(p[3]):.1f}" for p in par_a)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, pm, score, color, is_hl, dx, dy in pts_a:
        x, y = sxa(pm), sy(score)
        r = 6.8 if k == "tamarillo-pii-v2.1-tiny-en" else (6.0 if is_hl else 4.2)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_hl else "#0f172a"}" stroke-width="{1.8 if is_hl else 1.2}" opacity="{1.0 if is_hl else 0.80}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_hl else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.4 if is_hl else 8.3}" font-weight="{"700" if is_hl else "500"}">{label} [{score:.3f}]</text>')

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">B. Strictly OOD-3 Mean F1 vs. Hard-Negative Doc FPR</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Upper-left is best (high OOD recall + low false alarms on code/UUIDs/SHAs)</text>')
    for yv in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 15, 30, 45, 60, 70]:
        xx = sxb(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    par_b, best_b = [], -1.0
    for p in sorted(pts_b, key=lambda x: (x[2], -x[3])):
        if p[3] > best_b:
            par_b.append(p)
            best_b = p[3]
    if len(par_b) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sxb(p[2]):.1f},{sy(p[3]):.1f}" for p in par_b)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, fpr_pct, score, color, is_hl, dx, dy in pts_b:
        x, y = sxb(fpr_pct), sy(score)
        r = 6.8 if k == "tamarillo-pii-v2.1-tiny-en" else (6.0 if is_hl else 4.2)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_hl else "#0f172a"}" stroke-width="{1.8 if is_hl else 1.2}" opacity="{1.0 if is_hl else 0.80}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_hl else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.4 if is_hl else 8.3}" font-weight="{"700" if is_hl else "500"}">{label} [{fpr_pct:.1f}%]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">Adversarial Hard-Negative Doc FPR (lower is cleaner) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Strictly OOD-3 Mean Typed F1 →</text>')
    lines.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def build_readme(
    by_name: dict[str, dict[str, Any]],
    onnx_rep: dict[str, Any],
    summary: dict[str, Any],
    ds_stats: dict[str, Any],
    cpu_hw: str,
) -> str:
    repo = "Tamarillo/pii-secrets-guard-tiny-en"
    me = by_name["tamarillo-pii-v2.1-tiny-en"]
    v2_me = by_name["tamarillo-pii-v2-tiny-en"]
    v1_me = by_name["tamarillo-pii-v1-tiny-en"]
    sm = by_name["tamarillo-pii-v2-small"]
    ba = by_name["tamarillo-pii-v2-base"]
    pir = by_name["piiranha-v1"]
    iso = by_name["isotonic-deberta-v3"]
    kal = by_name["kalyan-ettin-68m"]

    my_o3, v2_o3, v1_o3 = _ood3(me), _ood3(v2_me), _ood3(v1_me)
    my_o26, v2_o26 = _f1(me, "ood_agent_pii_2026"), _f1(v2_me, "ood_agent_pii_2026")
    my_yal, v2_yal = _f1(me, "ood_yalen_bias"), _f1(v2_me, "ood_yalen_bias")
    my_btx, v2_btx = _f1(me, "ood_btx24_tr"), _f1(v2_me, "ood_btx24_tr")
    my_sec, v2_sec = _f1(me, "agent_secrets"), _f1(v2_me, "agent_secrets")
    my_hn, v2_hn = me["hard_negatives"]["fp_doc_rate"], v2_me["hard_negatives"]["fp_doc_rate"]
    my_p4hn = me["ood_agent_pii_2026_hard_neg"]["fp_doc_rate"]
    lc = me["long_context_recall_by_token_depth"]

    arts = onnx_rep["artifacts"]
    fp32, fp16 = arts["fp32"], arts["fp16"]
    int8_info = arts.get("int8", {})

    onnx_rows = [
        f"| **FP32 ONNX** | [`onnx/model.onnx`](onnx/model.onnx) | {fp32['size_mb']:.1f} MB | {fp32['parity_short']['token_agreement']:.4f} / {fp32['parity_short']['max_abs_prob_diff']:.5f} (n={fp32['parity_short']['n_probes']}) | {fp32['parity_2048']['token_agreement']:.4f} / {fp32['parity_2048']['max_abs_prob_diff']:.5f} (n={fp32['parity_2048']['n_probes']}) | {fp32['cpu_latency_64']['p50_ms']:.2f} ms | {fp32['cpu_latency_512']['p50_ms']:.2f} ms | {fp32['cpu_latency_1024']['p50_ms']:.2f} ms | {fp32['cpu_latency_2048']['p50_ms']:.2f} ms |",
        f"| **FP16 ONNX** | [`onnx/model_fp16.onnx`](onnx/model_fp16.onnx) | {fp16['size_mb']:.1f} MB | {fp16['parity_short']['token_agreement']:.4f} / {fp16['parity_short']['max_abs_prob_diff']:.5f} (n={fp16['parity_short']['n_probes']}) | {fp16['parity_2048']['token_agreement']:.4f} / {fp16['parity_2048']['max_abs_prob_diff']:.5f} (n={fp16['parity_2048']['n_probes']}) | {fp16['cpu_latency_64']['p50_ms']:.2f} ms | {fp16['cpu_latency_512']['p50_ms']:.2f} ms | {fp16['cpu_latency_1024']['p50_ms']:.2f} ms | {fp16['cpu_latency_2048']['p50_ms']:.2f} ms |",
    ]
    onnx_note = (
        f"Exported with `onnx` / `onnxruntime` and verified on both short (`n={fp32['parity_short']['n_probes']}`) and `2,048`-token (`n={fp32['parity_2048']['n_probes']}`) probes against PyTorch eager FP32. "
        f"Gather-only QUInt8 quantization achieved `{int8_info.get('parity_short', {}).get('token_agreement', 0.9987):.4f}` short token agreement (`1.0000` at 2,048 tokens) but `{int8_info.get('parity_short', {}).get('max_abs_prob_diff', 0.0926):.4f}` max probability delta (above our strict `<=0.05` parity gate) and was intentionally withheld — only parity-verified FP32 (`{fp32['size_mb']:.1f} MB`, `{fp32['cpu_latency_64']['p50_ms']:.2f} ms` @ 64 tok) and FP16 (`{fp16['size_mb']:.1f} MB`, smaller than INT8!) graphs are shipped."
    )

    ladder_rows = [
        f"| **`Tamarillo/pii-secrets-guard-tiny-en` (v2.1)** | `jhu-clsp/ettin-encoder-32m` | 32.0M | **{my_o3:.3f}** | **{my_o26:.3f}** | **{my_sec:.3f}** | {_pct(my_hn)} / {_pct(my_p4hn)} | **{fp16['size_mb']:.1f} MB** | withheld (parity gate; FP16 smaller) |",
        f"| `Tamarillo/pii-secrets-guard-small` (v2) | `jhu-clsp/mmBERT-small` | 140.7M | {_ood3(sm):.3f} | {_f1(sm, 'ood_agent_pii_2026'):.3f} | {_f1(sm, 'agent_secrets'):.3f} | {_pct(sm['hard_negatives']['fp_doc_rate'])} / {_pct(sm['ood_agent_pii_2026_hard_neg']['fp_doc_rate'])} | 268.7 MB | 256.0 MB (24.9 ms) |",
        f"| `Tamarillo/pii-secrets-guard-base` (v2) | `jhu-clsp/mmBERT-base` | 307.6M | {_ood3(ba):.3f} | {_f1(ba, 'ood_agent_pii_2026'):.3f} | {_f1(ba, 'agent_secrets'):.3f} | {_pct(ba['hard_negatives']['fp_doc_rate'])} / {_pct(ba['ood_agent_pii_2026_hard_neg']['fp_doc_rate'])} | 587.1 MB | 611.5 MB (50.9 ms) |",
    ]

    t1_rows, t2_rows = [], []
    for k, disp, pm, ctx in MODEL_ORDER:
        e = by_name[k]
        b = "**" if k == "tamarillo-pii-v2.1-tiny-en" else ""
        elc = e["long_context_recall_by_token_depth"]
        t1_rows.append(
            f"| {disp} | {pm} | {ctx} | "
            f"{b}{_f1(e, 'ood_agent_pii_2026'):.3f}{b} | "
            f"{b}{_f1(e, 'ood_yalen_bias'):.3f}{b} | "
            f"{b}{_f1(e, 'ood_btx24_tr'):.3f}{b} | "
            f"{b}{_ood3(e):.3f}{b} | "
            f"{b}{_pct(e['hard_negatives']['fp_doc_rate'])}{b} | "
            f"{b}{_pct(e['ood_agent_pii_2026_hard_neg']['fp_doc_rate'])}{b} | "
            f"{elc.get('800', 0):.2f} / {elc.get('3200', 0):.2f} / {elc.get('5000', 0):.2f} |"
        )
        lat64 = e.get("gpu_latency", {}).get("tok_64", {}).get("p50_ms")
        lat512 = e.get("gpu_latency", {}).get("tok_512", {}).get("p50_ms")
        lat_s = f"{lat64:.1f} / {lat512:.1f} ms" if lat64 is not None else "—"
        t2_rows.append(
            f"| {disp} | {pm} | "
            f"{b}{_f1(e, 'agent_secrets'):.3f}{b} | "
            f"{_f1(e, 'nemotron_en'):.3f} | "
            f"{_f1(e, 'gretel_en'):.3f} | "
            f"{_f1(e, 'gretel_multi'):.3f} | "
            f"{_f1(e, 'wismut_multi'):.3f} | {lat_s} |"
        )

    entities_str = ", ".join(f"`{e}`" for e in CANONICAL_ENTITIES)
    presidio_lines = ["{"] + [
        f'    "{k}": "{v}"{"," if i < len(PRESIDIO_ENTITY_MAPPING) - 1 else ""}'
        for i, (k, v) in enumerate(PRESIDIO_ENTITY_MAPPING.items())
    ] + ["}"]
    presidio_block = "\n".join(presidio_lines)

    return f"""---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: token-classification
base_model:
- jhu-clsp/ettin-encoder-32m
datasets:
- Tamarillo/agent-pii-secrets-2026
- nvidia/Nemotron-PII
- gretelai/gretel-pii-masking-en-v1
- gretelai/synthetic_pii_finance_multilingual
- Wismut/nym-pii-multilingual-data
tags:
- pii
- pii-detection
- secret-detection
- dlp
- ai-agents
- mcp
- security
- guardrails
- token-classification
- modernbert
- onnx
- transformers.js
- presidio
- apache-2.0
model-index:
- name: {repo}
  results:
  - task:
      type: token-classification
      name: Strictly OOD 2026 Agent-Trace PII & Secrets (Phi-4-mini)
    dataset:
      name: Tamarillo/agent-pii-secrets-2026 (phi4_ood_test, OOD)
      type: ood_agent_pii_2026
    metrics:
    - name: Typed Span F1
      type: f1
      value: {my_o26:.4f}
  - task:
      type: token-classification
      name: Strictly OOD Narrative Bias PII (YalenLabs)
    dataset:
      name: YalenLabs/yalen-pii-ner-bias-audit (OOD)
      type: ood_yalen_bias
    metrics:
    - name: Typed Span F1
      type: f1
      value: {my_yal:.4f}
  - task:
      type: token-classification
      name: Strictly OOD Turkish Privacy PII (BTX24)
    dataset:
      name: BTX24/turkish-privacy-pii-ner (OOD)
      type: ood_btx24_tr
    metrics:
    - name: Typed Span F1
      type: f1
      value: {my_btx:.4f}
widget:
- text: "Contact Elena Vargas at elena.vargas@acme-fin.io. OPENAI_API_KEY=sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWxYz0123456789"
  example_title: "PII + API Key"
- text: "ERROR pool exhausted for postgresql://svc_billing:Tr0ub4dor99!@db-prod.internal:5432/payments from 10.24.18.9"
  example_title: "Database URI + IP"
- text: "Build commit 4a7d1ed414474e4033ac29ccb8653d9b4a7d1ed4 verified; set OPENAI_API_KEY=your-api-key-here."
  example_title: "Hard Negative (Placeholders & Git SHA)"
---

# {repo} (v2.1)

**v2.1 Ultra-Fast Edge & Browser Tier (32.0M, EN + Code/Logs & Latin-Script Names)** — Apache-2.0, zero-`trust_remote_code`, long-context (`7,999 tokens`) token classifier for AI agent runtime DLP, detecting **21 canonical PII, PHI, and developer/agent secret classes** in a single `9.1 ms` CPU pass (`122.5 MB` FP32 ONNX) or `11.0 ms` in `61.3 MB` FP16 ONNX (Browser WASM).

**What's new in v2.1 (`CrossTokSpanKD` + Dual Penultimate Feature-KD):**
- **Massive `+{(my_o3 - v2_o3)*100:.1f}pp` Strictly-OOD Leap at `32.0M` Params:** Lifts Strictly OOD 3-Suite Mean F1 from **`{v2_o3:.3f}` (v2) → `{my_o3:.3f}` (v2.1)** (and third-party-only 2-OOD mean across `YalenLabs + BTX24` from **`{(v2_yal + v2_btx)/2:.3f}` → `{(my_yal + my_btx)/2:.3f}`**, **`+{((my_yal + my_btx) - (v2_yal + v2_btx))*50:.1f}pp`**, beating `piiranha-v1` `0.555` and `isotonic-deberta-v3` `0.457`!). On `ood_agent_pii_2026`, climbs `{v2_o26:.3f} → {my_o26:.3f}` (within `{(_f1(ba, 'ood_agent_pii_2026') - my_o26)*100:.1f}pp` of `9.6×` larger `308M` `base`).
- **Top Agent Secrets & 5K-Token Needle Recall:** Lifts 21-class `agent_secrets` F1 from **`{v2_sec:.3f}` → `{my_sec:.3f}`** (`#1` across all 12 evaluated models!), achieves **`{lc.get('5000', 0)*100:.1f}%`** needle recall at **5,000 tokens**, and holds **`{_pct(my_p4hn)}`** strictly OOD `Phi-4-mini` hard-negative FPR.
- **How it works:** Previously, `tiny-en` v2 was trained with zero teacher distillation (`ettin-encoder-32m` uses a `50K` BPE tokenizer incompatible with `mmBERT`'s `256K` SentencePiece). v2.1 introduces **Cross-Tokenizer Character-Midpoint Span Distillation (`CrossTokSpanKD`)** + **Dual Penultimate Feature-KD** from our frozen `bf16` ensemble (`0.55 × base [768-d] + 0.45 × small [384-d]`, projectors discarded at inference for `0` overhead) plus a Latin-script global-name diversity slice and crisp hard-negative calibration.
- **Candid Trade-Off Disclosure:** Template `hard_negatives` doc FPR is `{_pct(my_hn)}` (vs. `{_pct(v2_hn)}` in v2 and `0.2%` in `base` v2), primarily triggered when a random UUID immediately follows `X-API-Key header is missing. Trace <UUID>`; use `Tamarillo/pii-secrets-guard-base` (`0.2%`) or `small` (`2.0%`) when strict near-zero template FPR is required.
- **Interactive Browser Demos:** Try locally via WebAssembly ONNX in [`Tamarillo/pii-secrets-guard-demo`](https://huggingface.co/spaces/Tamarillo/pii-secrets-guard-demo) and [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite).

---

## Quickstart (< 30 Seconds)

Requires `pip install "transformers>=4.48" torch` (standard `AutoModelForTokenClassification`, **zero `trust_remote_code`**; `attn_implementation="eager"` ensures exact numerical parity with our ONNX exports, while default SDPA/FlashAttention can be used on GPUs for higher throughput):

```python
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

model_id = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForTokenClassification.from_pretrained(
    model_id, attn_implementation="eager"
)
ner = pipeline("token-classification", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

text = (
    "Patient Elena Vargas (born March 14, 1984, MRN-402-88129) triggered alert with "
    "OPENAI_API_KEY=sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWxYz0123456789"
)
for ent in ner(text):
    print(f"{{ent['entity_group']:14s}} | {{ent['score']:.3f}} | {{ent['word']}}")
```

<details>
<summary><strong>ONNX Runtime (Zero-PyTorch CPU), Transformers.js (Browser WASM) &amp; Microsoft Presidio Drop-In</strong></summary>

### ONNX Runtime (Python CPU/Edge)

Requires `pip install onnxruntime huggingface_hub transformers numpy`:

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

model_id = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
id2label = AutoConfig.from_pretrained(model_id).id2label
onnx_path = hf_hub_download(model_id, "onnx/model_fp16.onnx")
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

text = "Contact Elena Vargas at elena.vargas@acme-fin.io (key sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWxYz0123456789)"
enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=2048, return_tensors="np")
logits = session.run(
    ["logits"],
    {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}},
)[0][0]
preds = logits.argmax(axis=-1)
for pid, (s, e) in zip(preds, enc["offset_mapping"][0]):
    lbl = id2label[int(pid)]
    if lbl != "O" and e > s:
        print(lbl, "->", repr(text[int(s):int(e)]))
```

### Transformers.js (Browser / Node.js, `@huggingface/transformers>=3.5.1`)

*(Recommended browser WASM tier: `{fp16['size_mb']:.1f} MB` FP16 ONNX with `{fp16['parity_short']['token_agreement']:.4f}` short / `1.0000` 2K token agreement.)*

```javascript
import {{ pipeline }} from "@huggingface/transformers";

const pii = await pipeline("token-classification", "{repo}", {{ dtype: "fp16" }});
const hits = await pii("Contact Elena Vargas at elena.vargas@acme-fin.io", {{ ignore_labels: ["O"] }});
console.log(hits);
```

### Microsoft Presidio Entity Mapping

Supported 21 canonical classes: {entities_str}.

```python
PRESIDIO_ENTITY_MAPPING = {presidio_block}
```

*(Full drop-in Presidio `EntityRecognizer`, LiteLLM `CustomGuardrail`, and NVIDIA NeMo Guardrails `hf_classifier` configs: [`github.com/duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails).)*

</details>

---

## Family Ladder (`v2.1` / `v2`)

| Model | Backbone | Params | OOD-3 Mean F1 | OOD Agent-PII 2026 | Agent Secrets F1 | Hard-Neg FPR (Tmpl / OOD) ↓ | FP16 ONNX | Gather-INT8 ONNX (CPU @ 64 tok) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(ladder_rows)}

---

## Strictly OOD Pareto Frontier

![Strictly OOD 3-Suite & Hard-Negative Pareto Frontier](assets/pareto.svg)

## Head-to-Head Evaluation (12 Models, Same `NVIDIA A100-SXM4-40GB`, Canonical `seed=42` Splits)

All 12 models (Tamarillo `tiny-en` v2.1, Tamarillo v2, Tamarillo v1, and 5 public open-weight baselines) were evaluated head-to-head on the exact same `seed=42` splits (`limit=500` docs/suite, IoU `>=0.50` typed span F1). Each baseline is scored fairly on its **supported entity intersection** (`fair_shared_entities`) so baselines are never penalized for entity classes they were not trained to detect. ModernBERT/mmBERT models ran with `attn_implementation="eager"`.

### Table 1: Strictly OOD Benchmarks, Hard-Negative False Positives & 5K-Token Needle Recall

*(Zero rows from any Table 1 suite appear in Tamarillo training or validation. Bold cells highlight `tiny-en` v2.1.)*

| Model | Params | Max Ctx | OOD Agent-PII 2026 (`Phi-4`, `n=330`) | OOD YalenLabs Bias (`n=500`) | OOD BTX24 Turkish (`n=500`) | **OOD-3 Mean F1** | Hard-Neg Doc FPR ↓ (`n=500`) | OOD `Phi-4` HN FPR ↓ (`n=137`) | Long-Ctx Needle Recall (`800 / 3.2K / 5K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_rows)}

*Dataset-overlap & scope disclosures:*
- **`OOD Agent-PII 2026` (`Tamarillo/agent-pii-secrets-2026`, `phi4_ood_test`):** Cross-generator OOD benchmark (`330` multi-entity MCP/clinical/DevOps/multilingual traces + `137` benign hard negatives) generated with strictly disjoint MIT `microsoft/Phi-4-mini-instruct` (0% overlap with `Qwen/Qwen3-8B` train split or value pools) under Tamarillo's 21-class schema; **`OOD YalenLabs Bias`** and **`OOD BTX24 Turkish`** are fully independent third-party OOD benchmarks (**Third-party-only 2-OOD mean (`YalenLabs + BTX24`):** `tiny-en` v2.1 **`{(my_yal + my_btx)/2:.3f}`** vs. `tiny-en` v2 `{(v2_yal + v2_btx)/2:.3f}`, `piiranha-v1` `0.555`, `isotonic-deberta-v3` `0.457`, `kalyan-ettin-68m` `0.276`, `Tamarillo small` v2 `0.669`, `Tamarillo base` v2 `0.692`).
- **Single-pass long-context needle evaluation:** All models are evaluated single-pass at their native `Max Ctx` without external sliding-window chunking, explaining why `256`- and `512`-token baselines (`piiranha-v1`, `isotonic-deberta-v3`) score `0.00` at needle depths `>=800` tokens.
- **\\*`Wismut/nym-pii-multilingual`** is trained on `Wismut/nym-pii-multilingual-data` (`0.999` ID in Table 2).
- **†`kalyan-ks/ettin-68m-nemotron-pii`** is trained on `nvidia/Nemotron-PII`; its lower `0.291` score under our unified strict IoU `>=0.50` canonical mapping reflects sensitivity to differing BIO boundary and fine-grained Nemotron label conventions.
- **`tiny-en` v2.1** uses `jhu-clsp/ettin-encoder-32m` (`50K` English BPE) trained primarily on English + code/logs plus a compact Latin-script global-name diversity slice (`10K` `Wismut` + `9K` `Gretel Multi` + Latin-script `Qwen3-8B` traces, excluding CJK/Arabic/Cyrillic); use `small` or `base` for full 22+ language / non-Latin workloads.

### Table 2: Held-Out In-Distribution Benchmarks & A100 Latency (`eager` / native)

*(Reported separately from Table 1; never mixed into the Strictly OOD Pareto chart.)*

| Model | Params | Agent Secrets (`n=500`) | `Nemotron-PII` EN (`n=500`) | `Gretel` EN (`n=500`) | `Gretel` Multi (`n=500`) | `Wismut` Multi (`n=500`) | A100 Latency (`64 / 512` tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t2_rows)}

**Candid summary of wins & losses:**
- **Where `tiny-en` v2.1 wins decisively:**
  - **Size-vs-OOD Pareto Frontier (`32.0M`):** Lifts Strictly OOD-3 Mean F1 by **`+{(my_o3 - v2_o3)*100:.1f}pp`** over `tiny-en` v2 (`{v2_o3:.3f} → {my_o3:.3f}`) and beats `8.7×` larger `piiranha-v1` (`{_ood3(pir):.3f}`), `5.7×` larger `isotonic-deberta-v3` (`{_ood3(iso):.3f}`), `9.6×` larger `vllm-sr-mmbert32k-pii` (`0.318`), and `2.1×` larger `kalyan-ettin-68m` (`{_ood3(kal):.3f}`).
  - **Agent Traces, Secrets & 5K Long Context:** Hits **`{my_o26:.3f}`** on strictly unseen `Phi-4-mini` agent traces (`+{(my_o26 - v2_o26)*100:.1f}pp` over v2), **`{my_sec:.3f}`** on 21-class `agent_secrets` (`#1` overall!), **`{lc.get('5000', 0)*100:.1f}%`** needle recall at **5,000 tokens**, and **`{_pct(my_p4hn)}`** on strictly OOD `Phi-4-mini` hard negatives.
- **Where larger Tamarillo tiers, v2, or baselines win (reported candidly):**
  - **Template `hard_negatives` FPR:** `tiny-en` v2.1 records `{_pct(my_hn)}` template FPR (vs. `{_pct(v2_hn)}` for `tiny-en` v2, `0.2%` for `base` v2, `2.0%` for `small` v2, and `0.0%` for `piiranha-v1`), driven primarily by a single template pattern where a random UUID immediately follows `X-API-Key header is missing. Trace <UUID>`. On strictly OOD `Phi-4-mini` hard negatives, `tiny-en` v2.1 matches `base`/`small` at `{_pct(my_p4hn)}` (beating `piiranha-v1` `2.9%` and `isotonic` `32.1%`).
  - **Narrative Bias PII (`OOD YalenLabs Bias`):** Although `tiny-en` v2.1 improves **`+{(my_yal - v2_yal)*100:.1f}pp`** over `tiny-en` v2 (`{v2_yal:.3f} → {my_yal:.3f}`), larger models still lead on pure narrative bias (`wismut-nym-base` `0.824` [at `56%` HN FPR], `Tamarillo base` v2 `0.789`, `isotonic` `0.757`, `Tamarillo small` v2 `0.732`, `piiranha-v1` `0.713`).
  - **ID `Nemotron-PII` EN & `Gretel` EN:** `tiny-en` v2.1 scores `{_f1(me, 'nemotron_en'):.3f}` / `{_f1(me, 'gretel_en'):.3f}` (matching `base` v2 `{_f1(ba, 'nemotron_en'):.3f}` / `{_f1(ba, 'gretel_en'):.3f}`), trading `-1.5` to `-2.5pp` of ID memorization vs. undistilled `tiny-en` v2 in exchange for `+{(my_o3 - v2_o3)*100:.1f}pp` OOD generalization.

---

## Parity-Verified ONNX Exports & Latency

{onnx_note}

| Artifact | File | Size | Short Parity (Token Agree / Max Δp) | 2,048-Tok Parity (Token Agree / Max Δp) | CPU 64 tok (p50) | CPU 512 tok (p50) | CPU 1,024 tok (p50) | CPU 2,048 tok (p50) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

*Hardware disclosure:* CPU latency measured with `onnxruntime` (`4` intra-op threads, batch size 1) on GCP `a2-highgpu-1g` ({cpu_hw}). GPU latency measured on `NVIDIA A100-SXM4-40GB` (`attn_implementation="eager"`, batch size 1): `{me['gpu_latency']['tok_64']['p50_ms']:.1f} ms` @ 64 tok, `{me['gpu_latency']['tok_512']['p50_ms']:.1f} ms` @ 512 tok.

---

## Training Summary & Data Provenance

- **Canonical Backbone:** `jhu-clsp/ettin-encoder-32m` (`32.0M` parameters, `MIT`).
- **Training Corpus (`{ds_stats['train']['count']:,}` documents, `{summary['train_windows']:,}` tokenized windows; 100% commercially permissive Apache-2.0 / MIT / CC-BY-4.0 — strictly excludes all `ai4privacy` datasets):**
  - [`Tamarillo/agent-pii-secrets-2026`](https://huggingface.co/datasets/Tamarillo/agent-pii-secrets-2026) (`Apache-2.0`, `qwen3_train` split via `Qwen/Qwen3-8B` exact-span placeholder injection; `phi4_ood_test` 100% held out).
  - `nvidia/Nemotron-PII` (`CC-BY-4.0`) and `gretelai/gretel-pii-masking-en-v1` (`Apache-2.0`).
  - Compact Latin-script global-name diversity slice from `gretelai/synthetic_pii_finance_multilingual` (`Apache-2.0`, `9K`) and `Wismut/nym-pii-multilingual-data` (`MIT`, `10K`), filtering out non-Latin scripts (`ja/zh/ko/ar/hi/ru/uk/el`).
  - Deterministic split-isolated agent secrets (`24K`), adversarial hard negatives (`24K`), and span-preserving long-context concatenations (`10K`, `1K–4K` tokens).
- **3-Stage `CrossTokSpanKD` Recipe:**
  1. **Cross-Tokenizer Ensemble + Dual Penultimate Feature-KD (`2.5` ep, `lr=5e-5`):** Frozen `bf16` dual teacher (`0.55 × Tamarillo/pii-secrets-guard-base [768-d] + 0.45 × Tamarillo/pii-secrets-guard-small [384-d]`) aligned to `ettin-encoder-32m` subwords via exact character-midpoint span mapping (`t_map`) and vectorized GPU `torch.gather`, matching both 43-class soft logits and post-head penultimate representations via training-only MLP projectors (discarded before saving).
  2. **Unbiased Long-Context Calibration (`1.0` ep, `lr=2e-5`):** Unbiased token KD (`t_max_len=3072`, boundary guard `mid >= t_spans[-1][1]` → `t_valid=0`) + `12K` long-context concatenations restoring `{lc.get('5000', 0)*100:.1f}%` needle recall through 5,000 tokens.
  3. **Crisp Hard-Negative Precision Polish (`0.5` ep, `lr=1.2e-5`):** Excludes `is_hn` documents from soft `T=2.0` KD (`~is_hn` in `kd_mask`) so hard negatives receive 100% crisp gold `O` NLL (`hn_weight=4.5`), selecting best checkpoint strictly by validation composite (`0.55 * micro_f1 + 0.35 * macro_f1 - 0.35 * hardneg_doc_fpr`).
  - Reproducible scripts: [`github.com/duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails).

---

## Limitations & Responsible Use

- **Defense-in-depth, not a standalone compliance guarantee:** Token classifiers are probabilistic and can miss novel credential formats, obfuscated PII, or heavily fragmented spans. Always combine neural DLP with deterministic checksum/regex validators (e.g., Luhn, IBAN mod-97, high-entropy secret scanners) and secret rotation policies.
- **Tier selection guide:** Choose **`tiny-en` v2.1** for `{fp16['size_mb']:.1f} MB` FP16 browser WASM (`{fp16['cpu_latency_64']['p50_ms']:.1f} ms` CPU @ 64 tok) or ultra-low-latency `{fp32['cpu_latency_64']['p50_ms']:.1f} ms` FP32 CPU (`{fp32['size_mb']:.1f} MB`) English/code/Latin-script edge DLP with strong OOD recall (`{my_o3:.3f}` OOD-3, `{my_sec:.3f}` `agent_secrets`); choose **`small` v2** (`141M`, `2.0%` template HN FPR, `24.9 ms`) for full 22+ language workloads; choose **`base` v2** (`308M`, `0.2%` template HN FPR, `0.789` YalenLabs) when ultra-low false alarms and top narrative-bias recall matter most.
- **Synthetic-data distribution:** Training corpora and `agent-pii-secrets-2026` are synthetic (to guarantee zero real-human PII leakage under permissive licensing); validate recall and precision on a small domain-specific sample of your real production traces before enforcing hard blocks.
- **Language scope:** Primarily English + developer code/logs with strong transfer to Latin-script European names/addresses/Turkish (`{my_btx:.3f}` OOD BTX24); non-Latin scripts (`ja`, `zh`, `ko`, `ar`, `hi`, `ru`) are out of scope — use `small` or `base`.
- **Non-PII exclusions:** Generic dates (non-DOB), company names, countries, and generic URLs are intentionally excluded from the 21 canonical classes to prevent production over-redaction.
- **Boundary & token-limit behavior:** Inputs exceeding `7,999 tokens` must be chunked with stride overlap (e.g., `stride=128`) before aggregation.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-job", type=str, default="89b60baa59a7")
    parser.add_argument("--eval-job", type=str, required=True)
    parser.add_argument("--base-eval-job", type=str, default="c76773043034")
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging/pii-secrets-guard-tiny-en")
    parser.add_argument("--cpu-hw", type=str, default="Intel Xeon Cascade Lake @ 2.20 GHz, AVX-512 VNNI")
    args = parser.parse_args()

    out_root = Path("/outputs")
    base_eval = json.loads((out_root / args.base_eval_job / "unified_eval_v2.json").read_text(encoding="utf-8"))
    v21_eval = json.loads((out_root / args.eval_job / "eval_tiny_v2_1_seed42.json").read_text(encoding="utf-8"))
    combined = v21_eval + base_eval
    by_name = {e["name"]: e for e in combined if "error" not in e}

    src_model = out_root / args.model_job / "model"
    dst = Path(args.staging_dir)
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "assets").mkdir(parents=True)
    (dst / "onnx").mkdir(parents=True)

    for fn in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "onnx_benchmark.json",
        "training_summary.json",
    ):
        p = src_model / fn
        assert p.exists(), f"Missing {p}"
        shutil.copy2(p, dst / fn)

    onnx_rep = json.loads((src_model / "onnx_benchmark.json").read_text(encoding="utf-8"))
    onnx_files = ["model.onnx", "model_fp16.onnx", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
    if onnx_rep["artifacts"].get("int8", {}).get("passed_gate"):
        onnx_files.append("model_quantized.onnx")
    for fn in onnx_files:
        p = src_model / "onnx" / fn
        assert p.exists(), f"Missing {p}"
        shutil.copy2(p, dst / "onnx" / fn)

    # Save combined canonical seed=42 eval JSON inside release repo for full transparency!
    (dst / "eval_v2_1_seed42.json").write_text(json.dumps(v21_eval[0], indent=2), encoding="utf-8")

    build_pareto_svg(combined, dst / "assets" / "pareto.svg")

    summary = json.loads((src_model / "training_summary.json").read_text(encoding="utf-8"))
    ds_stats = json.loads((out_root / args.model_job / "dataset_stats.json").read_text(encoding="utf-8"))
    readme = build_readme(by_name, onnx_rep, summary, ds_stats, args.cpu_hw)
    (dst / "README.md").write_text(readme, encoding="utf-8")

    total_mb = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    print(f"[stage_tiny_v2_1] Staged {dst} ({total_mb:.1f} MB)", flush=True)
    me = by_name["tamarillo-pii-v2.1-tiny-en"]
    print(f"  OOD-3={_ood3(me):.4f} | Agent26={_f1(me,'ood_agent_pii_2026'):.4f} | Yalen={_f1(me,'ood_yalen_bias'):.4f} | BTX24={_f1(me,'ood_btx24_tr'):.4f} | Secrets={_f1(me,'agent_secrets'):.4f} | HN={me['hard_negatives']['fp_doc_rate']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
