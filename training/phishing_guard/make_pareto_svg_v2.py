"""Generate a crisp 2-panel SVG Pareto frontier chart for Tamarillo/phishing-guard v2:
  - Panel A: Strict 4-Suite Zero-Touch OOD ROC-AUC (n=3,931) vs. Parameter Count (log)
  - Panel B: Strict 4-Suite Zero-Touch OOD F1@0.50 (raw logits) vs. Benign Transactional FPR (%)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

OOD4 = ["ood_llmgen_phishing", "ood_zefang_emails", "ood_phi4_multilingual_2026", "ood_long_context_tail"]


def _ood4_stats(m: dict[str, Any]) -> tuple[float, float, float]:
    su = m["suites"]
    auc4 = sum(float(su[s]["roc_auc"]) for s in OOD4) / 4.0
    f1_4 = sum(float(su[s]["f1_050"]) for s in OOD4) / 4.0
    bt_fpr = float(su["ood_phi4_multilingual_2026"].get("benign_transactional_fpr_050", 0.0)) * 100.0
    return auc4, f1_4, bt_fpr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=str, required=True)
    ap.add_argument("--out-svg", type=str, required=True)
    args = ap.parse_args()

    models = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    cfg = {
        "tamarillo-phishing-tiny-en": ("Tamarillo tiny-en (32M)", "#ef4444", True, 10, 4, 10, -8),
        "tamarillo-phishing-small": ("Tamarillo small (141M)", "#f97316", True, -185, 16, 10, 14),
        "tamarillo-phishing-base": ("Tamarillo base (308M)", "#eab308", True, -195, -10, 10, -8),
        "cybersectony-distilbert-67m": ("cybersectony (67M, 313K/mo)", "#38bdf8", False, 10, -6, -180, -8),
        "dima806-roberta-125m": ("dima806 RoBERTa (125M)", "#22d3ee", False, 10, 12, -165, 12),
        "horizon-mmbert-307m-spam+fraud": ("Horizon-Labs base (308M)", "#a855f7", False, -195, 14, 10, -8),
        "ealvaradob-bert-335m": ("ealvaradob BERT (335M)", "#f472b6", False, -175, -8, -165, -8),
    }

    W, H = 980, 480
    mt, ph, pw = 84.0, 324.0, 402.0
    x_left, x_right = 68.0, 546.0

    min_x1, max_x1 = math.log10(22.0), math.log10(480.0)
    def sx1(pm: float) -> float:
        return x_left + ((math.log10(max(22.0, min(480.0, pm))) - min_x1) / (max_x1 - min_x1)) * pw

    def sy1(v: float) -> float:
        return mt + (1.0 - (max(0.55, min(1.00, v)) - 0.55) / 0.45) * ph

    def sx2(fpr_pct: float) -> float:
        return x_right + (max(0.0, min(100.0, fpr_pct)) / 100.0) * pw

    def sy2(v: float) -> float:
        return mt + (1.0 - (max(0.45, min(1.00, v)) - 0.45) / 0.55) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W/2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/phishing-guard v2 — 4-Suite Zero-Touch OOD Pareto Frontier</text>',
        f'<text x="{W/2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">Strict 4-Suite OOD (llmgen, zefang, Phi-4-mini 10L, 2K Tail; n=3,931) · In-Domain URL Test Excluded · Apache-2.0</text>',
    ]

    # Panel A
    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{mt-22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Strict 4-OOD Mean AUC vs. Params (log)</text>')
    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{mt-7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (10 langs, 2K trained / 8K RoPE)</text>')
    for yv in [0.60, 0.70, 0.80, 0.90, 0.98]:
        yy = sy1(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left+pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left-8:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 70, 140, 300]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    pts1, pts2 = [], []
    for k, (label, color, is_tam, dxl, dyl, dxr, dyr) in cfg.items():
        m = models.get(k)
        if not m or "error" in m:
            continue
        auc4, f1_4, bt_fpr = _ood4_stats(m)
        pm = float(m.get("params_m") or 140.0)
        pts1.append((label, pm, auc4, color, is_tam, dxl, dyl))
        pts2.append((label, bt_fpr, f1_4, color, is_tam, dxr, dyr))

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
        lines.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="8.6" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    # Panel B
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{mt-22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. 4-OOD F1@0.50 vs. Transactional FPR (%)</text>')
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{mt-7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Top-left is best (high default-0.50 F1 + ~0% legit-email FPR)</text>')
    for yv in [0.50, 0.65, 0.80, 0.95]:
        yy = sy2(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right+pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right-8:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 25, 50, 75, 100]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt+ph+16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    for label, fpr, score, color, is_tam, dx, dy in pts2:
        x, y = sx2(fpr), sy2(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 4.5}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" fill="{"#f8fafc" if is_tam else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="8.4" font-weight="{"700" if is_tam else "500"}">{label} [{fpr:.1f}%]</text>')

    lines.append(f'<text x="{x_left+pw/2:.1f}" y="{H-18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right+pw/2:.1f}" y="{H-18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Benign Transactional Email FPR@0.50 (%) ←</text>')
    lines.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt+ph/2:.1f})">Strict 4-Suite Zero-Touch OOD Metric →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_phish_v2] Wrote 2-panel {out}")


if __name__ == "__main__":
    main()
