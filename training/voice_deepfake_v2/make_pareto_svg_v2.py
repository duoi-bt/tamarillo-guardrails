"""Generate a crisp 2-panel Zero-Touch Public OOD SVG Pareto frontier chart for
Tamarillo/voice-deepfake-guard v2:
  - Panel A: 4-Suite Strict Zero-Touch OOD Mean ROC-AUC [Z4] (up = better; exact [Z4] EER% shown in labels!)
             vs. Parameter Count (log scale)
  - Panel B: 4-Suite Strict Zero-Touch OOD Mean ROC-AUC [Z4]
             vs. Same-Machine 4-Thread x86 CPU ONNX Latency @ 1.0s Audio (p50 ms, best parity-verified ONNX)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# (label, color, is_v2, dx_size, dy_size, dx_cpu, dy_cpu)
DISPLAY_CFG = {
    "tamarillo-v2-tiny-en": ("Tamarillo v2 tiny-en (23.7M)", "#22c55e", True, 9, -8, 10, -8),
    "tamarillo-v2-small-en": ("Tamarillo v2 small-en (94.6M)", "#10b981", True, -210, -10, 10, -10),
    "tamarillo-v2-base": ("Tamarillo v2 base (316M, Multi)", "#06b6d4", True, -210, -12, 10, -10),
    "tamarillo-v1-tiny-en": ("v1 tiny-en", "#64748b", False, 9, 14, 10, 14),
    "tamarillo-v1-small-en": ("v1 small-en", "#64748b", False, -90, 15, 10, 13),
    "tamarillo-v1-base": ("v1 base", "#64748b", False, -68, 15, 10, 14),
    "gustking-xlsr-315m": ("Gustking XLSR (316M, no ONNX)", "#38bdf8", False, -196, 15, -182, 16),
    "mo-thecreator-95m": ("mo-thecreator (95M, no ONNX)", "#94a3b8", False, -196, 4, 10, 4),
    "melodymachine-v2-95m": ("MelodyMachine-v2 (95M)", "#475569", False, -165, 4, 0, 0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--cpu-json", type=str, required=True)
    ap.add_argument("--out-svg", type=str, required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]
    cpu_map = json.loads(Path(args.cpu_json).read_text(encoding="utf-8"))

    pts1, pts2 = [], []
    for k, m in data.items():
        if k not in DISPLAY_CFG:
            continue
        auc = float(m["z4_mean_auc"])
        eer = float(m["z4_mean_eer"]) * 100.0
        pm = float(m["params_m"])
        label, color, is_v2, dxl, dyl, dxr, dyr = DISPLAY_CFG[k]
        pts1.append((k, label, pm, auc, eer, color, is_v2, dxl, dyl))
        if k in cpu_map:
            pts2.append((k, label, float(cpu_map[k]), auc, eer, color, is_v2, dxr, dyr))

    min_y, max_y = 0.55, 0.99
    min_x2, max_x2 = 15.0, 165.0

    W, H = 1000, 490
    mt, ph = 86.0, 330.0
    pw = 410.0
    x_left, x_right = 68.0, 554.0

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(16.0), math.log10(460.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(16.0, min(460.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(ms: float) -> float:
        t = (max(min_x2, min(max_x2, ms)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="27" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/voice-deepfake-guard v2 — Strict Zero-Touch OOD Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="45" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">4-Suite Strict Zero-Touch OOD Mean [Z4]: Commercial TTS, DFADD Diffusion, In-The-Wild, ASVspoof2021 LA (Identical Frozen Audio)</text>',
    ]

    # Panel A
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Zero-Touch OOD AUC vs. Parameter Count (log)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Smaller &amp; higher is better (brackets show [Z4] Mean EER ↓)</text>')

    for yv in [0.60, 0.70, 0.80, 0.90, 0.96]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [25, 50, 100, 200, 350]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    par1, best1 = [], -1.0
    for p in sorted(pts1, key=lambda x: x[2]):
        if p[3] > best1:
            par1.append(p)
            best1 = p[3]
    if len(par1) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx1(p[2]):.1f},{sy(p[3]):.1f}" for p in par1)}" fill="none" stroke="#22c55e" stroke-width="2.0" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, pm, auc, eer, color, is_v2, dx, dy in pts1:
        x, y = sx1(pm), sy(auc)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 4.5}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        txt = f"{label} [{eer:.1f}%]" if is_v2 or "v1" not in label else f"{label} [{eer:.1f}%]"
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.4" if is_v2 else "8.6"}" font-weight="{"700" if is_v2 else "500"}">{txt}</text>')

    # Panel B
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Zero-Touch OOD AUC vs. CPU ONNX @ 1.0s Audio</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">4-thread x86 Xeon, best 100%-parity ONNX (incumbents exported locally)</text>')

    for yv in [0.60, 0.70, 0.80, 0.90, 0.96]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [25, 50, 75, 100, 145]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv} ms</text>')

    par2, best2 = [], -1.0
    for p in sorted(pts2, key=lambda x: x[2]):
        if p[3] > best2:
            par2.append(p)
            best2 = p[3]
    if len(par2) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx2(p[2]):.1f},{sy(p[3]):.1f}" for p in par2)}" fill="none" stroke="#22c55e" stroke-width="2.0" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, lat, auc, eer, color, is_v2, dx, dy in pts2:
        x, y = sx2(lat), sy(auc)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 4.5}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.4" if is_v2 else "8.6"}" font-weight="{"700" if is_v2 else "500"}">{label} [{lat:.0f}ms]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">4-Thread x86 CPU ONNX Latency @ 1.0s Audio (p50 ms) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">4-Suite Strict Zero-Touch OOD Mean ROC-AUC [Z4] →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v2] Wrote 2-panel voice v2 Pareto SVG -> {out}", flush=True)


if __name__ == "__main__":
    main()
