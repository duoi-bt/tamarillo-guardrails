"""Generate a crisp 2-panel strictly-OOD SVG Pareto frontier chart for
Tamarillo/prompt-complexity-router v3 (`small` v3 + live `tiny-en`/`base` v2 + external baselines) —
100% unmodified public OOD suites ONLY (ZERO held-out/ID mixing and ZERO synthetic 2K inflation!):
  - Left Panel:  Public OOD 3-Suite Mean ROC-AUC (TwinRouterBench-2026 [n=970] +
                 Length-Inverted OOD [n=1,200] + Multilingual MGSM/Aya [n=400]) vs. Parameters (log scale)
  - Right Panel: Public OOD 3-Suite Mean ROC-AUC vs. A100-40GB Latency @ 512 Tokens (bs=1 p50 ms)
All neural models evaluated head-to-head on identical NVIDIA A100-SXM4-40GB hardware.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# (label, color, is_tamarillo, dx_size, dy_size, dx_lat, dy_lat)
DISPLAY_CFG = {
    "tamarillo-v3-tiny-en": ("Tamarillo v3 tiny-en (32M, EN)", "#ef4444", True, 10, 4, 10, 14),
    "tamarillo-v3-small": ("Tamarillo v3 small (141M, Multi)", "#f97316", True, -212, 17, -230, 17),
    "tamarillo-v2-base": ("Tamarillo v2 base (308M, Multi)", "#eab308", True, -214, -10, -230, -10),
    "routellm-bert-gpt4-aug": ("RouteLLM XLM-R (278M)", "#38bdf8", False, -174, -8, 10, -12),
    "nvidia-prompt-complexity": ("NVIDIA DeBERTa (184M)", "#a855f7", False, -175, 16, -182, 16),
    "moritz-deberta-zeroshot": ("DeBERTa-v3 Zero-Shot (184M)", "#94a3b8", False, -196, -6, -196, -6),
}


def _ood3_auc(m: dict[str, Any]) -> float | None:
    su = m.get("suites") or {}
    v1 = (su.get("ood_twinrouterbench_2026") or {}).get("roc_auc_hard_vs_easy")
    v2 = (su.get("ood_length_inverted") or {}).get("roc_auc")
    v3 = (su.get("ood_multilingual_mgsm_aya") or {}).get("roc_auc")
    if v1 is None or v2 is None or v3 is None:
        return None
    return (float(v1) + float(v2) + float(v3)) / 3.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    pts1, pts2 = [], []
    for k, m in data.items():
        if "error" in m or k not in DISPLAY_CFG:
            continue
        auc = _ood3_auc(m)
        if auc is None:
            continue
        pm = float(m.get("params_m") or 150.0)
        lat = (m.get("gpu_latency_512") or {}).get("p50_ms")
        label, color, is_tam, dxl, dyl, dxr, dyr = DISPLAY_CFG[k]
        pts1.append((k, label, pm, auc, color, is_tam, dxl, dyl))
        if lat is not None:
            pts2.append((k, label, float(lat), auc, color, is_tam, dxr, dyr))

    min_y, max_y = 0.38, 0.96
    min_x2, max_x2 = 5.0, 32.0

    W, H = 980, 480
    mt, ph = 84.0, 324.0
    pw = 402.0
    x_left, x_right = 68.0, 546.0

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(22.0), math.log10(460.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(22.0, min(460.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(ms: float) -> float:
        t = (max(min_x2, min(max_x2, ms)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/prompt-complexity-router v3 — Public OOD 3-Suite Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.0">Unweighted Mean ROC-AUC: TwinRouterBench-2026 (n=970) + Length-Inverted (n=1,200) + Multilingual MGSM/Aya (n=400) — 100% public, dataset-disjoint</text>',
    ]

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Quality vs. Parameter Count (log scale)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Smaller &amp; higher is better (Apache-2.0, 1-line RouteLLM drop-in, 3/3 ONNX)</text>')

    for yv in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 140, 220, 310]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    par1, best1 = [], -1.0
    for p in sorted(pts1, key=lambda x: x[2]):
        if p[3] > best1:
            par1.append(p)
            best1 = p[3]
    if len(par1) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx1(p[2]):.1f},{sy(p[3]):.1f}" for p in par1)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for k, label, pm, score, color, is_tam, dx, dy in pts1:
        x, y = sx1(pm), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6" opacity="{"1.0" if is_tam else "0.78"}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.5" if is_tam else "8.8"}" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Quality vs. A100-40GB Latency @ 512 Tok (ms)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Apples-to-apples 512-tok latency (Tamarillo scales natively to 2,048 tok)</text>')

    for yv in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [10, 15, 20, 25, 30]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv} ms</text>')

    par2, best2 = [], -1.0
    for p in sorted(pts2, key=lambda x: x[2]):
        if p[3] > best2:
            par2.append(p)
            best2 = p[3]
    if len(par2) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx2(p[2]):.1f},{sy(p[3]):.1f}" for p in par2)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for k, label, lat, score, color, is_tam, dx, dy in pts2:
        x, y = sx2(lat), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6" opacity="{"1.0" if is_tam else "0.78"}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.5" if is_tam else "8.8"}" font-weight="{"700" if is_tam else "500"}">{label} [{lat:.1f}ms]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">A100-40GB Latency @ 512 Tokens (bs=1 p50 ms) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Public OOD 3-Suite Mean ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v3] Wrote Public-OOD-3 2-panel {out}")


if __name__ == "__main__":
    main()
