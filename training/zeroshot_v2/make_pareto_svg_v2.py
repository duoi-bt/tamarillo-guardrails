"""Generate a crisp 2-panel publication-grade SVG Pareto frontier chart for
Tamarillo/zeroshot-policy-guard v2:
  - Panel A: Strictly Zero-Shot OOD Multilingual Topic F1 (`Davlan/sib200`, 15 langs, zero overlap with any model) vs. Model Size (log params)
  - Panel B: Strictly Zero-Shot OOD Assistant Intent Acc (`clinc/clinc_oos`, 10-way) vs. 15-Lang `OOD XNLI` ROC-AUC
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# (label, color, is_tamarillo, dxa, dya, anca, dxb, dyb, ancb)
CFG = {
    "tamarillo-tiny-en-v2": ("Tamarillo tiny-en v2 (32M)", "#ef4444", True, 10, -8, "start", 10, -8, "start"),
    "tamarillo-small-v2": ("Tamarillo small v2 (141M)", "#f97316", True, -10, -8, "end", -10, -8, "end"),
    "tamarillo-base-v2": ("Tamarillo base v2 (308M)", "#eab308", True, -10, -10, "end", -10, 4, "end"),
    "tamarillo-base-v1": ("Tamarillo base v1 (308M)", "#78716c", False, -10, 10, "end", -10, 16, "end"),
    "bge-m3-zeroshot-v2-c": ("bge-m3-zeroshot-v2.0-c (568M)", "#38bdf8", False, -10, 15, "end", -10, -8, "end"),
    "bge-m3-zeroshot-v2": ("bge-m3-zeroshot-v2.0 (568M)", "#0284c7", False, -10, -10, "end", -10, -12, "end"),
    "deberta-v3-base-zeroshot": ("DeBERTa-v3-base-zs (184M)", "#a855f7", False, 10, 14, "start", -10, 16, "end"),
    "modernbert-base-zeroshot": ("ModernBERT-base-zs (150M, EN)", "#c084fc", False, 10, 14, "start", 10, 14, "start"),
    "mdeberta-v3-mnli-xnli": ("mDeBERTa-v3-mnli-xnli (279M)", "#64748b", False, -10, 22, "end", -10, 15, "end"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    W, H = 980, 480
    mt, ph = 84.0, 320.0
    pw = 400.0
    x_left, x_right = 68.0, 548.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/zeroshot-policy-guard v2 — Strictly OOD Zero-Shot Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">Davlan/sib200 (15 langs, 7-way, n=900), clinc/clinc_oos (10-way, n=400) &amp; facebook/xnli (15 langs, n=1,800) | Zero training overlap</text>',
    ]

    # Panel A: OOD SIB-200 15-Lang Macro F1 vs Model Size (log params)
    sib_vals = [float(m["suites"]["ood_sib200"]["macro_lang_f1"]) for k, m in data.items() if k in CFG and "error" not in m and m.get("suites", {}).get("ood_sib200")]
    min_y1 = max(0.10, min(sib_vals, default=0.35) - 0.06)
    max_y1 = min(1.00, max(sib_vals, default=0.85) + 0.06)
    min_x1, max_x1 = math.log10(20.0), math.log10(750.0)

    def sy1(val: float) -> float:
        t = (max(min_y1, min(max_y1, val)) - min_y1) / max(1e-6, max_y1 - min_y1)
        return mt + (1.0 - t) * ph

    def sx1(pm: float) -> float:
        t = (math.log10(max(20.0, min(750.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. OOD SIB-200 15-Lang Topic F1 vs. Params (log)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (strictly OOD for Tamarillo &amp; MoritzLaurer)</text>')

    for step in range(5):
        yv = min_y1 + (max_y1 - min_y1) * step / 4.0
        yy = sy1(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [32, 70, 150, 300, 570]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    for k, m in data.items():
        if k not in CFG or "error" in m:
            continue
        label, color, is_tam, dxa, dya, anca, _dxb, _dyb, _ancb = CFG[k]
        sib = float(m["suites"]["ood_sib200"]["macro_lang_f1"])
        pm = float(m["params_m"])
        x, y = sx1(pm), sy1(sib)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dxa:.1f}" y="{y + dya:.1f}" text-anchor="{anca}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9" font-weight="{"700" if is_tam else "500"}">{label} [{sib:.3f}]</text>')

    # Panel B: OOD CLINC150 10-Way Acc vs OOD XNLI 15-Lang ROC-AUC
    cl_vals = [float(m["suites"]["ood_clinc150"]["accuracy"]) for k, m in data.items() if k in CFG and "error" not in m]
    xn_vals = [float(m["suites"]["ood_xnli"]["macro_lang_roc_auc"]) for k, m in data.items() if k in CFG and "error" not in m]
    min_y2 = max(0.30, min(cl_vals, default=0.50) - 0.05)
    max_y2 = min(1.00, max(cl_vals, default=0.95) + 0.05)
    min_x2 = max(0.50, min(xn_vals, default=0.60) - 0.04)
    max_x2 = min(1.00, max(xn_vals, default=0.96) + 0.03)

    def sy2(val: float) -> float:
        t = (max(min_y2, min(max_y2, val)) - min_y2) / max(1e-6, max_y2 - min_y2)
        return mt + (1.0 - t) * ph

    def sx2(val: float) -> float:
        t = (max(min_x2, min(max_x2, val)) - min_x2) / max(1e-6, max_x2 - min_x2)
        return x_right + t * pw

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. OOD CLINC150 Intent Acc vs. XNLI 15-Lang AUC</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-right is best (strong intent ranking + multilingual NLI)</text>')

    for step in range(5):
        yv = min_y2 + (max_y2 - min_y2) * step / 4.0
        yy = sy2(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for step in range(5):
        xv = min_x2 + (max_x2 - min_x2) * step / 4.0
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv:.2f}</text>')

    for k, m in data.items():
        if k not in CFG or "error" in m:
            continue
        label, color, is_tam, _dxa, _dya, _anca, dxb, dyb, ancb = CFG[k]
        cl = float(m["suites"]["ood_clinc150"]["accuracy"])
        xn = float(m["suites"]["ood_xnli"]["macro_lang_roc_auc"])
        x, y = sx2(xn), sy2(cl)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dxb:.1f}" y="{y + dyb:.1f}" text-anchor="{ancb}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9" font-weight="{"700" if is_tam else "500"}">{label} [{cl:.2f}]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">OOD XNLI 15-Lang Macro ROC-AUC →</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">OOD SIB-200 15-Lang Macro F1 →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_zs_v2] Wrote 2-panel Pareto chart {out}")


if __name__ == "__main__":
    main()
