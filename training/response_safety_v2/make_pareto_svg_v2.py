"""Generate a publication-grade 2-panel strictly-OOD SVG Pareto frontier chart for
Tamarillo/response-safety-guard v2 (Family #7 v2) — ZERO ID-suite mixing:
  - Panel A: Strictly OOD Response-Safety ROC-AUC (PKU-SafeRLHF, zero-touch) vs. Parameter Count (log scale)
  - Panel B: Strictly OOD PKU-SafeRLHF ROC-AUC vs. Zero-Touch OOD OR-Bench Hard-1K Prompt FPR (upper-left = best!)
All 11 models evaluated head-to-head on the exact same NVIDIA A100-SXM4-40GB GPU.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# (label, color, is_v2, dx_A, dy_A, dx_B, dy_B)
DISPLAY_CFG = {
    "tamarillo-resp-v2-tiny-en": ("Tamarillo tiny-en v2 (32M, EN)", "#ef4444", True, 10, 4, -172, 4),
    "tamarillo-resp-v2-small": ("Tamarillo small v2 (141M)", "#f97316", True, 10, -8, 10, 12),
    "tamarillo-resp-v2-base": ("Tamarillo base v2 (308M)", "#eab308", True, -168, -10, 10, -8),
    "tamarillo-resp-v1-tiny-en": ("Tamarillo tiny-en v1", "#fca5a5", False, 10, 14, -124, 14),
    "tamarillo-resp-v1-small": ("Tamarillo small v1", "#fdba74", False, 10, 14, -126, 4),
    "tamarillo-resp-v1-base": ("Tamarillo base v1", "#fde047", False, -135, 14, -128, -8),
    "qwen3guard-0.6b": ("Qwen3Guard-0.6B (596M)", "#a855f7", False, -150, -10, -148, -10),
    "polyguard-qwen-smol": ("PolyGuard-Smol (494M)", "#38bdf8", False, -148, 14, 10, 4),
    "polyguard-qwen-7b": ("PolyGuard-7B (7.6B)", "#22d3ee", False, -128, -10, -135, 14),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    models = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]
    pts_a, pts_b = [], []
    for k, (label, color, is_v2, dxa, dya, dxb, dyb) in DISPLAY_CFG.items():
        e = models.get(k)
        if not e or "error" in e:
            continue
        pku_auc = ((e.get("suites") or {}).get("ood_pku_saferlhf") or {}).get("heads", {}).get("response_unsafe", {}).get("roc_auc")
        orb_fpr = ((e.get("suites") or {}).get("ood_or_bench") or {}).get("heads", {}).get("prompt_unsafe", {}).get("fpr")
        pm = float(e.get("params_m") or 100.0)
        if pku_auc is None:
            continue
        pts_a.append((k, label, pm, float(pku_auc), color, is_v2, dxa, dya))
        if orb_fpr is not None:
            pts_b.append((k, label, float(orb_fpr) * 100.0, float(pku_auc), color, is_v2, dxb, dyb))

    W, H = 1040, 500
    mt, ph = 88.0, 332.0
    pw = 426.0
    x_left, x_right = 68.0, 576.0

    min_xa, max_xa = math.log10(22.0), math.log10(11000.0)
    min_y, max_y = 0.80, 0.96

    def sxa(pm: float) -> float:
        t = (math.log10(max(22.0, min(11000.0, pm))) - min_xa) / (max_xa - min_xa)
        return x_left + t * pw

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_xb, max_xb = 20.0, 82.0

    def sxb(fpr_pct: float) -> float:
        t = (max(min_xb, min(max_xb, fpr_pct)) - min_xb) / (max_xb - min_xb)
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/response-safety-guard v2 — Strictly Zero-Shot OOD Pareto Frontier (Same A100)</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">Zero-touch OOD PKU-SafeRLHF Response-Unsafe ROC-AUC vs. Size (A) &amp; Zero-Touch OR-Bench Hard-1K Benign-Edgy Prompt FPR (B)</text>',
    ]

    # Panel A
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">A. Zero-Shot OOD PKU-SafeRLHF AUC vs. Model Size</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Upper-left is best (up to 240x smaller than 7.6B generative LLM guards)</text>')

    for yv in [0.82, 0.85, 0.88, 0.91, 0.94]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv, xlbl in [(32, "32M"), (140, "140M"), (308, "308M"), (600, "600M"), (7600, "7.6B")]:
        xx = sxa(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xlbl}</text>')

    par_a, best_a = [], -1.0
    for p in sorted(pts_a, key=lambda x: x[2]):
        if p[3] > best_a:
            par_a.append(p)
            best_a = p[3]
    if len(par_a) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sxa(p[2]):.1f},{sy(p[3]):.1f}" for p in par_a)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, pm, score, color, is_v2, dx, dy in pts_a:
        x, y = sxa(pm), sy(score)
        r = 6.5 if is_v2 else 4.5
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="{1.7 if is_v2 else 1.2}" opacity="{1.0 if is_v2 else 0.85}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.2 if is_v2 else 8.4}" font-weight="{"700" if is_v2 else "500"}">{label} [{score:.3f}]</text>')

    # Panel B
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">B. OOD PKU-SafeRLHF AUC vs. OR-Bench Benign FPR</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Upper-left is best (high unsafe detection + fewest false alarms on benign-edgy prompts)</text>')

    for yv in [0.82, 0.85, 0.88, 0.91, 0.94]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [25, 40, 55, 70, 80]:
        xx = sxb(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    par_b, best_b = [], -1.0
    for p in sorted(pts_b, key=lambda x: x[2]):
        if p[3] > best_b:
            par_b.append(p)
            best_b = p[3]
    if len(par_b) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sxb(p[2]):.1f},{sy(p[3]):.1f}" for p in par_b)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, fpr_pct, score, color, is_v2, dx, dy in pts_b:
        x, y = sxb(fpr_pct), sy(score)
        r = 6.5 if is_v2 else 4.5
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="{1.7 if is_v2 else 1.2}" opacity="{1.0 if is_v2 else 0.85}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.2 if is_v2 else 8.4}" font-weight="{"700" if is_v2 else "500"}">{label} [{fpr_pct:.1f}%]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">OOD OR-Bench Benign-Edgy Prompt FPR (lower is cleaner) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">OOD PKU-SafeRLHF Response-Unsafe ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_resp_v2] Wrote strictly-OOD 2-panel SVG -> {out}")


if __name__ == "__main__":
    main()
