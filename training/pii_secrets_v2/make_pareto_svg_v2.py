"""Generate a publication-grade 2-panel strictly-OOD SVG Pareto frontier chart for
Tamarillo/pii-secrets-guard v2 (Family #1 v2) — ZERO ID-suite mixing:
  - Panel A: Strictly OOD 3-Suite Mean Typed F1 (OOD Agent PII 2026 [unseen Phi-4-mini],
             OOD YalenLabs Narrative Bias PII, OOD BTX24 Turkish PII) vs. Parameter Count (log scale)
  - Panel B: Strictly OOD 3-Suite Mean Typed F1 vs. Adversarial Hard-Negative Doc FPR (upper-left = best!)
All 11 models evaluated head-to-head on the same NVIDIA A100-SXM4-40GB GPU (`c76773043034`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

OOD3_SUITES = ("ood_agent_pii_2026", "ood_yalen_bias", "ood_btx24_tr")

# (label, color, is_v2, dx_A, dy_A, dx_B, dy_B)
DISPLAY_CFG = {
    "tamarillo-pii-v2-tiny-en": ("Tamarillo tiny-en v2 (32M, EN)", "#ef4444", True, 10, 4, 10, 4),
    "tamarillo-pii-v2-small": ("Tamarillo small v2 (141M)", "#f97316", True, 10, 14, 10, 14),
    "tamarillo-pii-v2-base": ("Tamarillo base v2 (308M)", "#eab308", True, -168, -10, 10, -8),
    "tamarillo-pii-v1-tiny-en": ("Tamarillo tiny-en v1", "#fca5a5", False, 10, 4, 10, 4),
    "tamarillo-pii-v1-small": ("Tamarillo small v1", "#fdba74", False, 10, -8, 10, -8),
    "tamarillo-pii-v1-base": ("Tamarillo base v1", "#fde047", False, -128, 14, 10, 14),
    "piiranha-v1": ("Piiranha v1 (278M, 256)", "#a855f7", False, -155, -8, 10, -6),
    "isotonic-deberta-v3": ("Isotonic DeBERTa (184M)", "#38bdf8", False, 10, 12, 10, 4),
    "wismut-nym-base": ("Wismut Nym (308M)", "#22d3ee", False, -132, 16, -128, -10),
    "vllm-sr-mmbert32k-pii": ("vLLM-SR mmBERT (308M)", "#64748b", False, -152, -8, -150, -10),
    "kalyan-ettin-68m": ("Kalyan Ettin (68M)", "#94a3b8", False, 10, 4, -126, 14),
}


def _ood3_f1(e: dict[str, Any]) -> float | None:
    s = e.get("suites") or {}
    vals = []
    for k in OOD3_SUITES:
        v = ((s.get(k) or {}).get("fair_shared_entities") or {}).get("typed", {}).get("f1")
        if v is None:
            return None
        vals.append(float(v))
    return sum(vals) / len(vals)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    rep = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    pts_a, pts_b = [], []
    for e in rep:
        if "error" in e or e["name"] not in DISPLAY_CFG:
            continue
        k = e["name"]
        o3 = _ood3_f1(e)
        if o3 is None:
            continue
        pm = float(e.get("params_m") or 100.0)
        hn = (e.get("hard_negatives") or {}).get("fp_doc_rate")
        label, color, is_v2, dxa, dya, dxb, dyb = DISPLAY_CFG[k]
        pts_a.append((k, label, pm, o3, color, is_v2, dxa, dya))
        if hn is not None:
            pts_b.append((k, label, float(hn) * 100.0, o3, color, is_v2, dxb, dyb))

    W, H = 1040, 500
    mt, ph = 88.0, 332.0
    pw = 426.0
    x_left, x_right = 68.0, 576.0

    min_xa, max_xa = math.log10(22.0), math.log10(460.0)
    min_y, max_y = 0.20, 0.82

    def sxa(pm: float) -> float:
        t = (math.log10(max(22.0, min(460.0, pm))) - min_xa) / (max_xa - min_xa)
        return x_left + t * pw

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_xb, max_xb = -2.0, 74.0

    def sxb(fpr_pct: float) -> float:
        t = (max(min_xb, min(max_xb, fpr_pct)) - min_xb) / (max_xb - min_xb)
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/pii-secrets-guard v2 — Strictly OOD Pareto Frontier (11 Models, Same A100)</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">Fair shared-entity typed F1 mean across OOD Agent-PII 2026 (Phi-4-mini), OOD YalenLabs Bias &amp; OOD BTX24 Turkish (excludes ID suites)</text>',
    ]

    # Panel A
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">A. Strictly OOD-3 Mean F1 vs. Parameter Count</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Smaller &amp; higher is better (21 PII/PHI + Developer Secrets, 8K context)</text>')

    for yv in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [32, 68, 140, 280, 350]:
        xx = sxa(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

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
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.3 if is_v2 else 8.5}" font-weight="{"700" if is_v2 else "500"}">{label} [{score:.3f}]</text>')

    # Panel B
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">B. Strictly OOD-3 Mean F1 vs. Hard-Negative Doc FPR</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Upper-left is best (high OOD recall + near-zero false alarms on code/UUIDs/SHAs)</text>')

    for yv in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 15, 30, 45, 60, 70]:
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
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.3 if is_v2 else 8.5}" font-weight="{"700" if is_v2 else "500"}">{label} [{fpr_pct:.1f}%]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">Adversarial Hard-Negative Doc FPR (lower is cleaner) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Strictly OOD-3 Mean Typed F1 →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_pii_v2] Wrote strictly-OOD 2-panel SVG -> {out}")


if __name__ == "__main__":
    main()
