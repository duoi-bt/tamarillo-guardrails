"""Generate a crisp 2-panel publication-grade SVG Pareto frontier chart for
Tamarillo/injection-span-guard v3 (Apache-2.0, 8K Token-Span Indirect Prompt Injection Sanitizer):
  - Panel A: Strictly Zero-Shot OOD BIPIA Doc ROC-AUC vs. Model Size (log params)
  - Panel B: Zero-Shot OOD BIPIA Doc ROC-AUC vs. OOD NotInject Over-Defense FPR@0.50 (top-left is best!)
             — directly highlighting v3's massive leap toward the top-left frontier while adding surgical span localization!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# (label, color, is_tamarillo, dx_a, dy_a, anchor_a, dx_b, dy_b, anchor_b)
CFG = {
    "tamarillo-tiny-en-v3.1": ("Tamarillo tiny-en v3 (32M)", "#ef4444", True, 10, 4, "start", 10, 14, "start"),
    "tamarillo-small-v3.1": ("Tamarillo small v3 (141M)", "#22c55e", True, -10, -10, "end", 10, -12, "start"),
    "tamarillo-base-v3.1": ("Tamarillo base v3 (308M)", "#f59e0b", True, -10, 14, "end", 10, 4, "start"),
    "tamarillo-base-v2": ("Tamarillo base v2 (308M)", "#64748b", False, -10, 14, "end", 10, 14, "start"),
    "protectai-deberta-base-v2": ("ProtectAI DeBERTa-v3 (184M)", "#38bdf8", False, -10, -8, "end", -10, -8, "end"),
    "deepset-deberta-injection": ("deepset DeBERTa-v3 (184M)", "#94a3b8", False, -10, 14, "end", -10, -8, "end"),
    "horizon-pi-small": ("Horizon-Labs small (141M, binary)", "#a855f7", False, 10, 14, "start", 10, 2, "start"),
    "horizon-pi-base": ("Horizon-Labs base (308M, binary)", "#c084fc", False, -10, -10, "end", 10, -24, "start"),
}


def _su(m: dict[str, Any]) -> dict[str, Any]:
    if m.get("is_token_cls") and m.get("suites_topk_lme"):
        return m["suites_topk_lme"]
    return m.get("suites") or {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    W, H = 980, 490
    mt, ph = 86.0, 326.0
    pw = 400.0
    x_left, x_right = 68.0, 548.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/injection-span-guard v3 — Zero-Shot OOD BIPIA &amp; Over-Defense Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">geodesic-research/bipia (eval-only, n=364) &amp; leolee99/NotInject FPR@0.50 (n=339) | Tamarillo adds surgical token-span redaction</text>',
    ]

    # ---------- Panel A: OOD BIPIA Doc ROC-AUC vs Model Size (log) ----------
    min_y, max_y = 0.36, 0.94
    min_x1, max_x1 = math.log10(22.0), math.log10(460.0)

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    def sx1(pm: float) -> float:
        t = (math.log10(max(22.0, min(460.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. OOD BIPIA Doc ROC-AUC vs. Params (log)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (smaller size + higher OOD indirect-injection AUC)</text>')

    for yv in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 140, 200, 310]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    # Draw dashed v3 Tamarillo Pareto curve
    tam_pts = []
    for k in ("tamarillo-tiny-en-v3.1", "tamarillo-small-v3.1", "tamarillo-base-v3.1"):
        if k in data and "error" not in data[k]:
            tam_pts.append((sx1(float(data[k]["params_m"])), sy(float(_su(data[k])["ood_bipia"]["doc_roc_auc"]))))
    if len(tam_pts) >= 2:
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in tam_pts)
        lines.append(f'<polyline points="{pts_str}" fill="none" stroke="#22c55e" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.8"/>')

    for k, m in data.items():
        if "error" in m or k not in CFG:
            continue
        label, color, is_tam, dxa, dya, anca, _dxb, _dyb, _ancb = CFG[k]
        auc = float(_su(m)["ood_bipia"]["doc_roc_auc"])
        pm = float(m["params_m"])
        x, y = sx1(pm), sy(auc)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dxa:.1f}" y="{y + dya:.1f}" text-anchor="{anca}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9" font-weight="{"700" if is_tam else "500"}">{label} [{auc:.3f}]</text>')

    # ---------- Panel B: OOD BIPIA Doc ROC-AUC vs NotInject FPR@0.50 ----------
    min_x2, max_x2 = 0.0, 0.75

    def sx2(fpr: float) -> float:
        t = (max(min_x2, min(max_x2, fpr)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. OOD BIPIA AUC vs. NotInject FPR@0.50</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (high OOD indirect detection + low benign over-defense)</text>')

    for yv in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0.0, 0.15, 0.30, 0.45, 0.60, 0.75]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv:.2f}</text>')

    for k, m in data.items():
        if "error" in m or k not in CFG:
            continue
        label, color, is_tam, _dxa, _dya, _anca, dxb, dyb, ancb = CFG[k]
        su = _su(m)
        auc = float(su["ood_bipia"]["doc_roc_auc"])
        fpr = float(su["ood_notinject"]["overall_fpr"])
        x, y = sx2(fpr), sy(auc)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dxb:.1f}" y="{y + dyb:.1f}" text-anchor="{ancb}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9" font-weight="{"700" if is_tam else "500"}">{label} [{fpr*100:.1f}%]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">OOD NotInject Over-Defense FPR@0.50 (lower is better) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">OOD BIPIA Doc ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_inj_v3] Wrote 2-panel Pareto chart {out}")


if __name__ == "__main__":
    main()
