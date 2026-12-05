"""Generate a crisp 2-panel Dataset-Disjoint OOD SVG Pareto frontier chart for
Tamarillo/factcheck-gate-guard v2:
  - Panel A: Public OOD-2 Mean Macro-F1 (ood_real_mixed + ood_multilingual_routing; brackets show OOD-2 Mean AUC!)
             vs. Parameter Count (log scale)
  - Panel B: Public OOD-2 Mean Macro-F1
             vs. Same-Machine A100 GPU Latency @ 64 Tokens (p50 ms)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

OOD2 = ("ood_real_mixed", "ood_multilingual_routing")

# (label, color, is_v2, dx_size, dy_size, dx_gpu, dy_gpu)
DISPLAY_CFG = {
    "tamarillo-v2-tiny-en": ("Tamarillo v2 tiny-en (32M)", "#22c55e", True, 10, -8, 10, -8),
    "tamarillo-v2-small": ("Tamarillo v2 small (141M, Multi)", "#10b981", True, -195, -11, 10, -10),
    "tamarillo-v2-base": ("Tamarillo v2 base (308M, Multi)", "#06b6d4", True, -210, -12, 10, -10),
    "tamarillo-v1-tiny-en": ("v1 tiny-en", "#64748b", False, 10, 14, 10, 14),
    "tamarillo-v1-small": ("v1 small", "#64748b", False, -75, 14, 10, 14),
    "tamarillo-v1-base": ("v1 base", "#64748b", False, -68, 15, 10, 14),
    "vllmsr-mmbert32k": ("vllm-sr/mmbert32k (308M, TRC)", "#38bdf8", False, -198, 16, -188, 17),
    "vllmsr-halugate-sentinel": ("vllm-sr/halugate-sentinel (150M)", "#94a3b8", False, -180, 14, 10, 4),
    "moritz-deberta-zeroshot": ("Moritz DeBERTa-v3 NLI (184M)", "#475569", False, -180, -10, 10, -8),
}


def _ood2(m: dict) -> tuple[float, float]:
    su = m["suites"]
    f1 = sum(float(su[k]["macro_f1"]) for k in OOD2) / len(OOD2)
    auc = sum(float(su[k]["roc_auc"]) for k in OOD2) / len(OOD2)
    return f1, auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--out-svg", type=str, required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    pts1, pts2 = [], []
    for k, m in data.items():
        if k not in DISPLAY_CFG or "suites" not in m:
            continue
        f1, auc = _ood2(m)
        pm = float(m["params_m"])
        lat = float(m["gpu_latency_64"]["p50_ms"])
        label, color, is_v2, dxl, dyl, dxr, dyr = DISPLAY_CFG[k]
        pts1.append((k, label, pm, f1, auc, color, is_v2, dxl, dyl))
        pts2.append((k, label, lat, f1, auc, color, is_v2, dxr, dyr))

    min_y, max_y = 0.60, 1.00
    W, H = 1000, 490
    mt, ph = 86.0, 330.0
    pw = 410.0
    x_left, x_right = 68.0, 554.0

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(20.0), math.log10(450.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(20.0, min(450.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    max_lat = max(p[2] for p in pts2) * 1.12
    min_x2, max_x2 = 0.0, max(35.0, max_lat)

    def sx2(ms: float) -> float:
        t = (max(min_x2, min(max_x2, ms)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="27" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/factcheck-gate-guard v2 — Dataset-Disjoint OOD Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="45" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">OOD-2 Mean Macro-F1 across English Real Mixed (SimpleQA+FRAMES vs HumanEvalPack+GSM8K) &amp; 10-Lang Multilingual Routing (TyDiQA vs Aya)</text>',
    ]

    # Panel A
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. OOD-2 Mean Macro-F1 vs. Parameters (log)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Smaller &amp; higher is better (brackets show OOD-2 Mean AUC)</text>')

    for yv in [0.65, 0.75, 0.85, 0.92, 0.98]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 120, 200, 350]:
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
    for k, label, pm, f1, auc, color, is_v2, dx, dy in pts1:
        x, y = sx1(pm), sy(f1)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 4.5}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.2" if is_v2 else "8.5"}" font-weight="{"700" if is_v2 else "500"}">{label} [{auc:.3f}]</text>')

    # Panel B
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. OOD-2 Mean Macro-F1 vs. A100 Latency @ 64 tok</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Same-machine A100-SXM4-40GB eager/BF16 p50 ms (bs=1)</text>')

    for yv in [0.65, 0.75, 0.85, 0.92, 0.98]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    step_x = max(5, int(round(max_x2 / 5 / 5) * 5))
    for xv in range(step_x, int(max_x2) + 1, step_x):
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
    for k, label, lat, f1, auc, color, is_v2, dx, dy in pts2:
        x, y = sx2(lat), sy(f1)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 4.5}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.2" if is_v2 else "8.5"}" font-weight="{"700" if is_v2 else "500"}">{label} [{lat:.1f}ms]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">A100 GPU Inference Latency @ 64 Tokens (p50 ms) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Dataset-Disjoint OOD-2 Mean Macro-F1 →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v2] Wrote factcheck v2 Pareto SVG -> {out}", flush=True)


if __name__ == "__main__":
    main()
