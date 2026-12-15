#!/usr/bin/env python3
"""Generate a crisp 2-panel publication-grade SVG Pareto chart for Tamarillo/ai-image-forensics-guard v3:
  - Panel A: 4-Suite Zero-Shot [4Z] Mean EER ↓ vs. Model Size (log params) with v2 -> v3 upgrade arrows
  - Panel B: Real-World Robustness Frontier — OpenFake Reddit EER ↓ vs. Social-Recompressed EER ↓ (bottom-left is best!)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CFG = {
    "tamarillo-v3-tiny": ("Tamarillo tiny v3 (22M, 384px)", "#f59e0b", True),
    "tamarillo-v2-tiny": ("tiny v2.1", "#94a3b8", False),
    "tamarillo-v3-small": ("Tamarillo small v3 (93M, 224px)", "#ef4444", True),
    "tamarillo-v3-base": ("Tamarillo base v3 (316M, 384px)", "#f97316", True),
    "tamarillo-v2-small": ("small v2", "#94a3b8", False),
    "tamarillo-v2-base": ("base v2 (93M)", "#64748b", False),
    "haywoodsloan-195m": ("haywoodsloan (195M)", "#c084fc", False),
    "ateeqq-siglip-93m": ("Ateeqq SigLIP (93M)", "#38bdf8", False),
    "commfor-vit-22m": ("CommFor ViT-S (22M)", "#94a3b8", False),
    "organika-sdxl-87m": ("Organika SDXL (87M, NC)", "#64748b", False),
    "umm-maybe-86m": ("umm-maybe (87M)", "#64748b", False),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--out-svg", type=str, required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    W, H = 980, 495
    mt, ph = 86.0, 326.0
    pw = 400.0
    x_left, x_right = 68.0, 548.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#facc15"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/ai-image-forensics-guard v3 — ICML-2025 Effort-SVD Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">4-Suite Zero-Shot [4Z] Mean EER (OpenFake Core, Reddit, Synthbuster, Social-Recomp) — lower EER is better!</text>',
    ]

    # ---------- Panel A: 4Z Mean EER ↓ vs Params (log) ----------
    min_y1, max_y1 = 15.0, 40.0
    min_x1, max_x1 = math.log10(16.0), math.log10(420.0)

    def sy1(eer_pct: float) -> float:
        t = (max(min_y1, min(max_y1, eer_pct)) - min_y1) / (max_y1 - min_y1)
        return mt + (1.0 - t) * ph  # bottom is lower (better) EER!

    def sx1(pm: float) -> float:
        t = (math.log10(max(16.0, min(420.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. 4-Suite Zero-Shot [4Z] EER ↓ vs. Size</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Bottom-left is best · small v3 (-4.1pp) &amp; base v3 (#1 18.19%) lead frontier</text>')

    for yv in [18, 22, 26, 30, 34, 38]:
        yy = sy1(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv}%</text>')
    for xv in [22, 50, 93, 200, 320]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    # v2 -> v3 arrow for small (same 93M params!)
    if "tamarillo-v2-small" in data and "tamarillo-v3-small" in data:
        x1 = sx1(float(data["tamarillo-v2-small"]["params_m"]))
        y1 = sy1(float(data["tamarillo-v2-small"]["z4_mean_eer"]) * 100.0)
        y2 = sy1(float(data["tamarillo-v3-small"]["z4_mean_eer"]) * 100.0)
        lines.append(f'<line x1="{x1:.1f}" y1="{y1 + 5:.1f}" x2="{x1:.1f}" y2="{y2 - 8:.1f}" stroke="#facc15" stroke-width="2" marker-end="url(#arr)"/>')

    # Pareto polyline through tiny v3 (or v2.1) -> small v3 -> base v3
    tiny_k = "tamarillo-v3-tiny" if "tamarillo-v3-tiny" in data else "tamarillo-v2-tiny"
    pts = []
    for k in (tiny_k, "tamarillo-v3-small", "tamarillo-v3-base"):
        if k in data:
            pts.append(f"{sx1(float(data[k]['params_m'])):.1f},{sy1(float(data[k]['z4_mean_eer']) * 100.0):.1f}")
    if len(pts) >= 2:
        lines.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#f97316" stroke-width="2" stroke-dasharray="5,4" opacity="0.8"/>')

    pos_a = {
        tiny_k: (9, 13, "start"),
        "tamarillo-v3-small": (-9, 14, "end"),
        "tamarillo-v3-base": (-9, -9, "end"),
        "tamarillo-v2-small": (-9, -6, "end"),
        "haywoodsloan-195m": (-9, -7, "end"),
        "ateeqq-siglip-93m": (9, -6, "start"),
        "commfor-vit-22m": (9, -7, "start"),
        "organika-sdxl-87m": (9, 12, "start"),
        "umm-maybe-86m": (9, -7, "start"),
    }
    for k, (dx, dy, anc) in pos_a.items():
        if k not in data:
            continue
        label, color, is_tam = CFG[k]
        eer = float(data[k]["z4_mean_eer"]) * 100.0
        pm = float(data[k]["params_m"])
        x, y = sx1(pm), sy1(eer)
        r = 6.5 if is_tam else 4.5
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anc}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="8.8" font-weight="{"700" if is_tam else "500"}">{label} [{eer:.1f}%]</text>')

    # ---------- Panel B: OpenFake Reddit EER ↓ vs Social-Recompressed EER ↓ ----------
    min_y2, max_y2 = 17.0, 44.0
    min_x2, max_x2 = 18.0, 42.0

    def sy2(soc_pct: float) -> float:
        t = (max(min_y2, min(max_y2, soc_pct)) - min_y2) / (max_y2 - min_y2)
        return mt + (1.0 - t) * ph

    def sx2(red_pct: float) -> float:
        t = (max(min_x2, min(max_x2, red_pct)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Social-Recomp EER ↓ vs. OpenFake Reddit EER ↓</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Bottom-left is best · v3 beats Ateeqq on Reddit (21.6%) &amp; Social-Recomp (-6.6pp)</text>')

    for yv in [20, 26, 32, 38, 44]:
        yy = sy2(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv}%</text>')
    for xv in [20, 25, 30, 35, 40]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    pos_b = {
        "tamarillo-v3-base": (9, -8, "start"),
        "tamarillo-v3-small": (9, 13, "start"),
        tiny_k: (9, 12, "start"),
        "ateeqq-siglip-93m": (9, -7, "start"),
        "haywoodsloan-195m": (9, -7, "start"),
        "organika-sdxl-87m": (-9, 12, "end"),
        "umm-maybe-86m": (-9, -7, "end"),
    }
    for k, (dx, dy, anc) in pos_b.items():
        if k not in data:
            continue
        label, color, is_tam = CFG[k]
        su = data[k]["suites"]
        red = float(su["ood_openfake_reddit"]["eer"]) * 100.0
        soc = float(su["ood_social_recompressed"]["eer"]) * 100.0
        x, y = sx2(red), sy2(soc)
        r = 6.5 if is_tam else 4.8
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anc}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="8.8" font-weight="{"700" if is_tam else "500"}">{label} [{red:.1f}/{soc:.1f}%]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">← Model Size (Parameters, log scale)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">← OpenFake Reddit EER (lower is better)</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">← 4-Suite Zero-Shot [4Z] EER (lower is better)</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_img_v3] Wrote {out}")


if __name__ == "__main__":
    main()
