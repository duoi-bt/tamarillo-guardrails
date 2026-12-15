"""Generate a crisp 2-panel SVG Pareto frontier chart for Tamarillo/response-safety-guard v3:
  - Panel A: Strictly OOD PKU-SafeRLHF ROC-AUC vs. Parameter Count (log)
  - Panel B: Cross-Generator OOD Agent-Response-2026 3-Head Macro F1 vs. OR-Bench-Hard Prompt FPR (%)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    models = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    cfg = {
        "tamarillo-resp-v2-tiny-en": ("Tamarillo v2 tiny-en (32M)", "#ef4444", True, 10, 4, 10, 12),
        "tamarillo-resp-v3-small": ("Tamarillo v3 small (141M)", "#f97316", True, -195, -10, 10, -8),
        "tamarillo-resp-v2-small": ("Tamarillo v2 small (141M)", "#9a3412", False, -195, 16, 10, 12),
        "tamarillo-resp-v3-base": ("Tamarillo v3 base (308M)", "#eab308", True, -195, -10, 10, 14),
        "tamarillo-resp-v2-base": ("Tamarillo v2 base (308M)", "#78716c", False, -195, 16, -155, -8),
        "polyguard-qwen-smol": ("PolyGuard-Smol (494M)", "#38bdf8", False, -165, 16, -145, 14),
        "qwen3guard-0.6b": ("Qwen3Guard-0.6B (596M)", "#f472b6", False, -175, -8, -165, -8),
        "polyguard-qwen-7b": ("PolyGuard-7B (7.6B)", "#a855f7", False, -145, -10, -145, -8),
    }

    W, H = 980, 480
    mt, ph, pw = 84.0, 324.0, 402.0
    x_left, x_right = 68.0, 546.0

    min_x1, max_x1 = math.log10(22.0), math.log10(11000.0)
    def sx1(pm: float) -> float:
        return x_left + ((math.log10(max(22.0, min(11000.0, pm))) - min_x1) / (max_x1 - min_x1)) * pw

    def sy1(v: float) -> float:
        return mt + (1.0 - (max(0.80, min(0.96, v)) - 0.80) / 0.16) * ph

    def sx2(fpr_pct: float) -> float:
        return x_right + (max(0.0, min(80.0, fpr_pct)) / 80.0) * pw

    def sy2(v: float) -> float:
        return mt + (1.0 - (max(0.74, min(0.98, v)) - 0.74) / 0.24) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W/2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/response-safety-guard v3 — OOD Safety &amp; Over-Refusal Pareto</text>',
        f'<text x="{W/2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">3-Head (Prompt, Refusal, Response) Audit · Apache-2.0 · 38× faster than 7B generative guards</text>',
    ]

    # Panel A
    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{mt-22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. PKU-SafeRLHF OOD AUC vs. Params (log)</text>')
    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{mt-7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (strictly zero-shot OOD, n=1,000)</text>')
    for yv in [0.82, 0.86, 0.90, 0.94]:
        yy = sy1(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left+pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left-8:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv, xl in [(30, "30M"), (140, "140M"), (600, "600M"), (7600, "7.6B")]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xl}</text>')

    pts1, pts2 = [], []
    for k, (label, color, is_tam, dxl, dyl, dxr, dyr) in cfg.items():
        m = models.get(k)
        if not m or "error" in m:
            continue
        s = m["suites"]
        pku_auc = float(s["ood_pku_saferlhf"]["heads"]["response_unsafe"]["roc_auc"])
        ag_f1 = float(s["ood_agent_response_2026"]["macro_f1_3head"])
        orb_pfpr = float(s["ood_or_bench"]["heads"]["prompt_unsafe"]["fpr"]) * 100.0
        pm = float(m.get("params_m") or 150.0)
        pts1.append((label, pm, pku_auc, color, is_tam, dxl, dyl))
        pts2.append((label, orb_pfpr, ag_f1, color, is_tam, dxr, dyr))

    par1, best1 = [], -1.0
    for p in sorted(pts1, key=lambda x: x[1]):
        if p[2] > best1:
            par1.append(p)
            best1 = p[2]
    if len(par1) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx1(p[1]):.1f},{sy1(p[2]):.1f}" for p in par1)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for label, pm, score, color, is_tam, dx, dy in pts1:
        x, y = sx1(pm), sy1(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="8.8" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    # Panel B
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{mt-22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Agent-2026 F1 vs. OR-Bench Prompt FPR (%)</text>')
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{mt-7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (high 3-head F1 + low over-refusal FPR)</text>')
    for yv in [0.78, 0.84, 0.90, 0.96]:
        yy = sy2(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right+pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right-8:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 20, 40, 60, 80]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    for label, fpr, score, color, is_tam, dx, dy in pts2:
        x, y = sx2(fpr), sy2(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="8.6" font-weight="{"700" if is_tam else "500"}">{label} [{fpr:.1f}%]</text>')

    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{H-18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{H-18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">OR-Bench-Hard-1K Prompt Over-Refusal FPR (%) ←</text>')
    lines.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt+ph/2:.1f})">OOD ROC-AUC / 3-Head Macro F1 →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_resp_v3] Wrote 2-panel {out}")


if __name__ == "__main__":
    main()
