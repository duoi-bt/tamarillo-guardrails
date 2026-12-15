"""Generate a crisp 2-panel strictly-OOD SVG Pareto frontier chart for
Tamarillo/toxicity-safety-guard v3:
  - Panel A: Public OOD-2 Mean ROC-AUC (TextDetox 15L OOD + JBB-Behaviors OOD) vs. Parameter Count (log)
  - Panel B: Public OOD-2 Mean ROC-AUC vs. OR-Bench-Hard-1K Over-Refusal Toxicity FPR (lower is better!)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _ood2_auc(m: dict[str, Any]) -> float | None:
    su = m.get("suites") or {}
    td = (su.get("ood_textdetox_multi") or {}).get("macro_lang_roc_auc")
    jbb = ((su.get("ood_jbb_behaviors") or {}).get("safety_head") or {}).get("roc_auc")
    if td is None or jbb is None:
        return None
    return 0.5 * (float(td) + float(jbb))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    cfg = {
        "tamarillo-v2-tiny-en": ("Tamarillo v2 tiny-en (32M)", "#ef4444", True, 10, 4, 10, 12),
        "tamarillo-v3-small": ("Tamarillo v3 small (141M)", "#f97316", True, -195, -10, 10, 4),
        "tamarillo-v2-small": ("Tamarillo v2 small (141M)", "#9a3412", False, -195, 16, -155, 16),
        "tamarillo-v3-base": ("Tamarillo v3 base (308M)", "#eab308", True, -200, -10, 10, -8),
        "tamarillo-v2-base": ("Tamarillo v2 base (308M)", "#78716c", False, -200, 16, -160, -8),
        "unitary-unbiased-toxic-roberta": ("Unitary RoBERTa (125M)", "#38bdf8", False, -148, 16, 10, 14),
        "unitary-multilingual-toxic-xlm-r": ("Unitary XLM-R (278M)", "#22d3ee", False, -170, -8, 10, -6),
        "snlp-roberta-toxicity": ("s-nlp RoBERTa (125M)", "#a855f7", False, 10, -6, 10, 4),
        "qwen3guard-gen-0.6b": ("Qwen3Guard-0.6B (596M)", "#f472b6", False, -195, -8, -175, -8),
    }

    W, H = 980, 480
    mt, ph = 84.0, 324.0
    pw = 402.0
    x_left, x_right = 68.0, 546.0
    min_y, max_y = 0.55, 0.94

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(22.0), math.log10(780.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(22.0, min(780.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(fpr_pct: float) -> float:
        t = max(0.0, min(60.0, fpr_pct)) / 60.0
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/toxicity-safety-guard v3 — Public OOD &amp; Over-Refusal Pareto</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">Public OOD-2 Mean AUC (TextDetox 15L + JBB-Behaviors) vs. Params &amp; OR-Bench-Hard-1K Over-Refusal FPR</text>',
    ]

    # Panel A
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Public OOD-2 Mean AUC vs. Params (log)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (Apache-2.0, 100%-parity ONNX)</text>')
    for yv in [0.60, 0.70, 0.80, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 100, 300, 600]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    pts1, pts2 = [], []
    for k, (label, color, is_tam, dxl, dyl, dxr, dyr) in cfg.items():
        m = data.get(k)
        if not m or "error" in m:
            continue
        auc = _ood2_auc(m)
        if auc is None:
            continue
        pm = float(m.get("params_m") or 150.0)
        fpr = float(((m.get("suites") or {}).get("ood_or_bench_hard") or {}).get("fpr_toxicity", 0.0)) * 100.0
        pts1.append((label, pm, auc, color, is_tam, dxl, dyl))
        pts2.append((label, fpr, auc, color, is_tam, dxr, dyr))

    par1, best1 = [], -1.0
    for p in sorted(pts1, key=lambda x: x[1]):
        if p[2] > best1:
            par1.append(p)
            best1 = p[2]
    if len(par1) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx1(p[1]):.1f},{sy(p[2]):.1f}" for p in par1)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for label, pm, score, color, is_tam, dx, dy in pts1:
        x, y = sx1(pm), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="9" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    # Panel B: OOD-2 Mean AUC vs OR-Bench-Hard-1K Toxicity FPR (%)
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Public OOD-2 AUC vs. OR-Bench Tox FPR (%)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (high OOD detection + low benign-edgy FPR)</text>')
    for yv in [0.60, 0.70, 0.80, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 15, 30, 45, 60]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    for label, fpr, score, color, is_tam, dx, dy in pts2:
        x, y = sx2(fpr), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="8.8" font-weight="{"700" if is_tam else "500"}">{label} [{fpr:.1f}%]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">OR-Bench-Hard-1K Benign-Edgy Toxicity FPR (%) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Public OOD 2-Suite Mean ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_tox_v3] Wrote 2-panel {out}")


if __name__ == "__main__":
    main()
