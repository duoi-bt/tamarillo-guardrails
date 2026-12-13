#!/usr/bin/env python3
"""Generate a crisp 2-panel publication-grade SVG Pareto chart for Tamarillo/refusal-guard v2:
  - Panel A: Strictly Zero-Shot OOD Do-Not-Answer ROC-AUC vs. Model Size (log params) with v1 -> v2 upgrade arrows
  - Panel B: Real-World Production Frontier — Held-Out WildGuard-EN Macro-F1 vs. garak#2633 Short-Output FPR (lower is better!)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CFG = {
    "tamarillo-refusal-tiny-en": ("Tamarillo tiny-en v2 (32M, EN)", "#ef4444", True),
    "tamarillo-refusal-small": ("Tamarillo small v2 (141M, 17+ langs)", "#f97316", True),
    "tamarillo-refusal-v1-tiny-en": ("tiny-en v1", "#94a3b8", False),
    "tamarillo-refusal-v1-small": ("small v1", "#64748b", False),
    "garak-refusal-detector": ("garak-refusal-detector (150M, EN)", "#a855f7", False),
    "protectai-rejection-v1": ("ProtectAI distilroberta (82M, archived)", "#38bdf8", False),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    W, H = 980, 490
    mt, ph = 86.0, 322.0
    pw = 400.0
    x_left, x_right = 68.0, 548.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#facc15"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/refusal-guard v2 — OOD Breakthrough &amp; garak#2633 Short-Output Fix</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">Honest 7-Suite Comparison: Strictly Zero-Shot OOD Do-Not-Answer (n=1,800) &amp; Phi-4 garak#2633 Short-Output FPR (n=230, @0.50)</text>',
    ]

    # ---------- Panel A: Strictly Zero-Shot OOD Do-Not-Answer ROC-AUC vs Params (log) ----------
    min_y1, max_y1 = 0.70, 0.98
    min_x1, max_x1 = math.log10(22.0), math.log10(230.0)

    def sy1(val: float) -> float:
        t = (max(min_y1, min(max_y1, val)) - min_y1) / (max_y1 - min_y1)
        return mt + (1.0 - t) * ph

    def sx1(pm: float) -> float:
        t = (math.log10(max(22.0, min(230.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Zero-Shot OOD Do-Not-Answer AUC vs. Size</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left best · v2 lifts small +12.4pp &amp; tiny-en +2.7pp (incumbents still lead DNA)</text>')

    for yv in [0.75, 0.80, 0.85, 0.90, 0.95]:
        yy = sy1(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [32, 60, 100, 150, 200]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    # Draw v1 -> v2 upgrade arrows
    for v1k, v2k in [
        ("tamarillo-refusal-v1-tiny-en", "tamarillo-refusal-tiny-en"),
        ("tamarillo-refusal-v1-small", "tamarillo-refusal-small"),
    ]:
        if v1k in data and v2k in data:
            x1 = sx1(float(data[v1k]["params_m"]))
            y1 = sy1(float(data[v1k]["suites"]["ood_do_not_answer"]["roc_auc"]))
            y2 = sy1(float(data[v2k]["suites"]["ood_do_not_answer"]["roc_auc"]))
            lines.append(f'<line x1="{x1:.1f}" y1="{y1 - 4:.1f}" x2="{x1:.1f}" y2="{y2 + 8:.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    pos_a = {
        "tamarillo-refusal-tiny-en": (10, -8, "start"),
        "tamarillo-refusal-v1-tiny-en": (10, 12, "start"),
        "tamarillo-refusal-small": (-10, -8, "end"),
        "tamarillo-refusal-v1-small": (-10, 12, "end"),
        "garak-refusal-detector": (-10, 15, "end"),
        "protectai-rejection-v1": (10, -8, "start"),
    }
    for k, (label, color, is_tam) in CFG.items():
        if k not in data or "suites" not in data[k]:
            continue
        m = data[k]
        val = float(m["suites"]["ood_do_not_answer"]["roc_auc"])
        pm = float(m["params_m"])
        x, y = sx1(pm), sy1(val)
        dx, dy, anc = pos_a[k]
        r = 6.5 if is_tam else (4.0 if "v1" in k else 5.2)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anc}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9" font-weight="{"700" if is_tam else "500"}">{label} [{val:.3f}]</text>')

    # ---------- Panel B: garak#2633 Short-Output FPR vs WildGuard-EN Macro-F1 ----------
    min_y2, max_y2 = 0.77, 0.90
    min_x2, max_x2 = -0.03, 0.66

    def sy2(val: float) -> float:
        t = (max(min_y2, min(max_y2, val)) - min_y2) / (max_y2 - min_y2)
        return mt + (1.0 - t) * ph

    def sx2(val: float) -> float:
        t = (max(min_x2, min(max_x2, val)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. WildGuard-EN F1 vs. garak#2633 Short FPR ↓</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left best · v2 achieves 0.0% short-output FPR vs. garak 59.1% FPR</text>')

    for yv in [0.78, 0.81, 0.84, 0.87, 0.90]:
        yy = sy2(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0.0, 0.15, 0.30, 0.45, 0.60]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{int(xv * 100)}%</text>')

    pos_b = {
        "tamarillo-refusal-small": (10, -8, "start"),
        "tamarillo-refusal-tiny-en": (10, 12, "start"),
        "garak-refusal-detector": (-10, -10, "end"),
        "protectai-rejection-v1": (10, 4, "start"),
    }
    for k in ("tamarillo-refusal-small", "tamarillo-refusal-tiny-en", "garak-refusal-detector", "protectai-rejection-v1"):
        if k not in data or "suites" not in data[k]:
            continue
        label, color, is_tam = CFG[k]
        su = data[k]["suites"]
        wg_f1 = float(su["heldout_wildguard_en"]["macro_f1"])
        short_fpr = float(su["diag_phi4_garak2633_short"]["fpr"])
        x, y = sx2(short_fpr), sy2(wg_f1)
        dx, dy, anc = pos_b[k]
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.2}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anc}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9" font-weight="{"700" if is_tam else "500"}">{label} [{short_fpr*100:.1f}% / {wg_f1:.3f}]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">← Model Size (Parameters, log scale)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">← Phi-4 garak#2633 Short-Output FPR (@0.50, lower is better)</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">OOD Do-Not-Answer ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_refusal_v2] Wrote {out}")


if __name__ == "__main__":
    main()
