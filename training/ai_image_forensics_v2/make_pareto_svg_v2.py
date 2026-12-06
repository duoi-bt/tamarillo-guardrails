"""Generate a crisp 2-panel strictly-OOD SVG Pareto frontier chart for
Tamarillo/ai-image-forensics-guard v2:
  - Panel A: 3-Corpus Unique Zero-Touch OOD Mean ROC-AUC (brackets: U3 Mean EER % ↓) vs. Parameter Count (log scale)
  - Panel B: 4-Suite Strict Zero-Touch OOD Mean ROC-AUC (brackets: CPU p50 ms) vs. Same-Machine 4-Thread CPU FP32 ONNX Latency
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

UNIQUE_3Z = ("ood_openfake_core", "ood_openfake_reddit", "ood_synthbuster")

# (label, color, is_v2, dx_a, dy_a, dx_b, dy_b)
DISPLAY_CFG = {
    "tamarillo-v2-tiny": ("Tamarillo v2.1 tiny (21.8M, 384px)", "#ef4444", True, 10, -10, 10, -12),
    "tamarillo-v2-small": ("Tamarillo v2 small (92.9M, 224px)", "#f97316", True, -206, 16, 10, -10),
    "tamarillo-v2-base": ("Tamarillo v2 base (93.2M, 384px)", "#eab308", True, -206, -12, -214, -10),
    "commfor-vit-22m": ("CommunityForensics-ViT (21.8M)", "#38bdf8", False, 10, 14, 10, 14),
    "ateeqq-siglip-93m": ("Ateeqq SigLIP (92.9M, no ONNX)", "#a78bfa", False, -188, -2, 10, 14),
    "organika-sdxl-87m": ("Organika SDXL (86.8M, NC)", "#94a3b8", False, -172, -10, 10, -10),
    "umm-maybe-86m": ("umm-maybe (86.8M, no ONNX)", "#64748b", False, -175, 16, 10, 14),
    "haywoodsloan-195m": ("haywoodsloan (195M, no ONNX)", "#22d3ee", False, -198, -10, 0, 0),
}


def _u3(m: dict) -> tuple[float, float]:
    s = m["suites"]
    return (
        sum(float(s[k]["eer"]) for k in UNIQUE_3Z) / 3.0,
        sum(float(s[k]["roc_auc"]) for k in UNIQUE_3Z) / 3.0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--cpu-json", type=str, required=True)
    ap.add_argument("--out-svg", type=str, required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]
    cpu_map = json.loads(Path(args.cpu_json).read_text(encoding="utf-8"))

    pts_a, pts_b = [], []
    for k, m in data.items():
        if "error" in m or k not in DISPLAY_CFG:
            continue
        label, color, is_v2, dxa, dya, dxb, dyb = DISPLAY_CFG[k]
        u3_eer, u3_auc = _u3(m)
        pts_a.append((k, label, float(m["params_m"]), u3_auc, u3_eer * 100.0, color, is_v2, dxa, dya))
        if k in cpu_map:
            pts_b.append((k, label, float(cpu_map[k]), float(m["z4_mean_auc"]), float(m["z4_mean_eer"]) * 100.0, color, is_v2, dxb, dyb))

    min_y, max_y = 0.62, 0.92
    min_x1, max_x1 = math.log10(16.0), math.log10(260.0)
    min_x2, max_x2 = 50.0, 350.0

    W, H = 980, 480
    mt, ph = 84.0, 324.0
    pw = 402.0
    x_left, x_right = 68.0, 546.0

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    def sx1(pm: float) -> float:
        t = (math.log10(max(16.0, min(260.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(ms: float) -> float:
        t = (max(min_x2, min(max_x2, ms)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/ai-image-forensics-guard v2 — Public OOD Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">OpenFake Core 2026 (n=2,000), OpenFake Reddit (1,600), Synthbuster (1,200) &amp; Social-Media Recompressed (1,700) — 100% dataset-disjoint</text>',
    ]

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.5" font-weight="700">A. 3-Corpus Unique Zero-Touch AUC vs. Params</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Smaller &amp; higher is better (brackets: U3 Mean EER % ↓)</text>')
    for yv in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [20, 40, 80, 150, 220]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    par1, best1 = [], -1.0
    for p in sorted(pts_a, key=lambda x: x[2]):
        if p[3] > best1:
            par1.append(p)
            best1 = p[3]
    if len(par1) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx1(p[2]):.1f},{sy(p[3]):.1f}" for p in par1)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for k, label, pm, auc, eer, color, is_v2, dx, dy in pts_a:
        x, y = sx1(pm), sy(auc)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 5.0}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9.0" font-weight="{"700" if is_v2 else "500"}">{label} [{eer:.1f}%]</text>')

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.5" font-weight="700">B. 4-Suite Zero-Touch OOD AUC vs. CPU ONNX Latency</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">4-thread x86 Xeon (a2-highgpu-1g) CPU FP32 ONNX (bs=1 p50 ms)</text>')
    for yv in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [80, 140, 200, 260, 320]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv} ms</text>')

    par2, best2 = [], -1.0
    for p in sorted(pts_b, key=lambda x: x[2]):
        if p[3] > best2:
            par2.append(p)
            best2 = p[3]
    if len(par2) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx2(p[2]):.1f},{sy(p[3]):.1f}" for p in par2)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for k, label, lat, auc, eer, color, is_v2, dx, dy in pts_b:
        x, y = sx2(lat), sy(auc)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 5.0}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9.0" font-weight="{"700" if is_v2 else "500"}">{label} [{lat:.0f}ms]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">4-Thread x86 CPU FP32 ONNX Latency (p50 ms) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Mean Zero-Touch Public OOD ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v2] Wrote 2-panel AI-image v2 Pareto SVG -> {out}")


if __name__ == "__main__":
    main()
