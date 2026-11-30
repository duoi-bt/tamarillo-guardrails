"""Generate a publication-grade 2-panel strictly-OOD SVG Pareto frontier chart for
Tamarillo/ai-text-forensics-guard v2 (Family #7 v2) — ZERO ID-suite or same-family Qwen3 mixing:
  - Left Panel (A):  Real-World Humanized-AI vs. ESL Human Macro-F1 (`ood_humanized_ai_vs_esl_ielts`)
                     vs. Parameter Count (log scale) — measures robustness against 2nd-pass LLM humanizers
                     WITHOUT falsely accusing non-native (IELTS ESL) human writers!
  - Right Panel (B): Strictly-OOD 6-Suite Mean ROC-AUC
                     (Humanizer-2026 [unseen Phi-4-mini], DeepSeek-R1-Distill-Llama-8B [strictly unseen family],
                      RAID Unseen Models, RAID Unseen Domains, RAID Unseen Attacks, External dmitva)
                     vs. IELTS ESL Human False Positive Rate @ 0.50 (lower is better!)
All 10 models evaluated head-to-head on the same NVIDIA A100-SXM4-40GB GPU (`bebc212d097b`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# Strictly OOD 6-Suite Mean ROC-AUC (uses strictly unseen DeepSeek-R1 instead of Qwen3-4B!)
OOD6_SUITES = (
    "ood_humanizer_2026",
    "ood_frontier_2026_deepseek-ai/DeepSeek-R1-Distill-Llama-8B_all",
    "ood_raid_unseen_models",
    "ood_raid_unseen_domains",
    "ood_raid_unseen_attacks",
    "ood_dmitva",
)

# (label, color, is_v2, dx_A, dy_A, dx_B, dy_B)
DISPLAY_CFG = {
    "tamarillo-tiny-en-v2": ("Tamarillo tiny-en v2 (32M)", "#ef4444", True, 10, 4, 10, 14),
    "tamarillo-small-en-v2": ("Tamarillo small-en v2 (150M)", "#f97316", True, 10, 14, 10, 3),
    "tamarillo-base-en-v2": ("Tamarillo base-en v2 (396M)", "#eab308", True, -172, -10, 10, -9),
    "tamarillo-tiny-en-v1": ("Tamarillo tiny-en v1", "#fca5a5", False, 10, 4, 10, 4),
    "tamarillo-small-en-v1": ("Tamarillo small-en v1", "#fdba74", False, 10, 13, 10, -7),
    "tamarillo-base-en-v1": ("Tamarillo base-en v1", "#fde047", False, -138, 15, 10, -8),
    "desklib-v1.01": ("Desklib v1.01* (434M)", "#a855f7", False, -142, 4, -145, -10),
    "fakespot-roberta": ("Fakespot† (125M)", "#38bdf8", False, 10, -8, 10, -8),
    "radar-vicuna-7b": ("RADAR-Vicuna (355M)", "#64748b", False, -145, 4, 10, 4),
    "openai-roberta-large": ("OpenAI RoBERTa-L (355M)", "#94a3b8", False, -162, -10, 10, -6),
}


def _ood6_auc(m: dict[str, Any]) -> float | None:
    su = m.get("suites") or {}
    vals = [(su.get(k) or {}).get("roc_auc") for k in OOD6_SUITES]
    clean = [float(v) for v in vals if v is not None]
    return (sum(clean) / len(clean)) if len(clean) == len(OOD6_SUITES) else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    pts_a, pts_b = [], []
    for k, m in data.items():
        if "error" in m or k not in DISPLAY_CFG:
            continue
        su = m.get("suites") or {}
        hf1 = (su.get("ood_humanized_ai_vs_esl_ielts") or {}).get("macro_f1")
        o6 = _ood6_auc(m)
        esl_fpr = (su.get("ood_esl_human") or {}).get("fpr_at_050")
        pm = float(m.get("params_m") or 125.0)
        label, color, is_v2, dxa, dya, dxb, dyb = DISPLAY_CFG[k]
        if hf1 is not None:
            pts_a.append((k, label, pm, float(hf1), color, is_v2, dxa, dya))
        if o6 is not None and esl_fpr is not None:
            pts_b.append((k, label, float(esl_fpr) * 100.0, float(o6), color, is_v2, dxb, dyb))

    W, H = 1020, 500
    mt, ph = 88.0, 332.0
    pw = 418.0
    x_left, x_right = 68.0, 566.0

    # Panel A scales: x = log10(params_m) [22..600], y = Macro-F1 [0.42..0.98]
    min_xa, max_xa = math.log10(22.0), math.log10(600.0)
    min_ya, max_ya = 0.42, 0.99

    def sxa(pm: float) -> float:
        t = (math.log10(max(22.0, min(600.0, pm))) - min_xa) / (max_xa - min_xa)
        return x_left + t * pw

    def sya(val: float) -> float:
        t = (max(min_ya, min(max_ya, val)) - min_ya) / (max_ya - min_ya)
        return mt + (1.0 - t) * ph

    # Panel B scales: x = ESL FPR% [0..55], y = OOD-6 AUC [0.62..1.00]
    min_xb, max_xb = 0.0, 54.0
    min_yb, max_yb = 0.62, 1.005

    def sxb(fpr_pct: float) -> float:
        t = (max(min_xb, min(max_xb, fpr_pct)) - min_xb) / (max_xb - min_xb)
        return x_right + t * pw

    def syb(val: float) -> float:
        t = (max(min_yb, min(max_yb, val)) - min_yb) / (max_yb - min_yb)
        return mt + (1.0 - t) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/ai-text-forensics-guard v2 — Adversarial Humanizer &amp; ESL Fairness Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">10 models on same A100-40GB · Strictly OOD (excludes Qwen3-4B &amp; MAGE-ID) · *Desklib RAID-ID; †Fakespot dmitva overlap</text>',
    ]

    # --- Panel A ---
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">A. 2nd-Pass Humanized AI vs. IELTS ESL Macro-F1 vs. Size</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Unseen Phi-4-mini Humanized vs. 1,200 IELTS ESL Human Essays (smaller &amp; higher = better)</text>')

    for yv in [0.45, 0.55, 0.65, 0.75, 0.85, 0.95]:
        yy = sya(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 125, 250, 435]:
        xx = sxa(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    par_a, best_a = [], -1.0
    for p in sorted(pts_a, key=lambda x: x[2]):
        if p[3] > best_a:
            par_a.append(p)
            best_a = p[3]
    if len(par_a) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sxa(p[2]):.1f},{sya(p[3]):.1f}" for p in par_a)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, pm, score, color, is_v2, dx, dy in pts_a:
        x, y = sxa(pm), sya(score)
        r = 6.5 if is_v2 else 4.5
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="{1.7 if is_v2 else 1.2}" opacity="{1.0 if is_v2 else 0.85}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.5 if is_v2 else 8.8}" font-weight="{"700" if is_v2 else "500"}">{label} [{score:.3f}]</text>')

    # --- Panel B ---
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 24:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12.8" font-weight="700">B. Strictly OOD-6 Mean AUC vs. IELTS ESL Human FPR</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.8">Upper-left is best (high OOD detection accuracy + low false accusations on ESL humans)</text>')

    for yv in [0.65, 0.75, 0.85, 0.90, 0.95, 1.00]:
        yy = syb(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [0, 10, 20, 30, 40, 50]:
        xx = sxb(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}%</text>')

    par_b, best_b = [], -1.0
    for p in sorted(pts_b, key=lambda x: x[2]):
        if p[3] > best_b:
            par_b.append(p)
            best_b = p[3]
    if len(par_b) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sxb(p[2]):.1f},{syb(p[3]):.1f}" for p in par_b)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.9"/>')
    for k, label, fpr_pct, score, color, is_v2, dx, dy in pts_b:
        x, y = sxb(fpr_pct), syb(score)
        r = 6.5 if is_v2 else 4.5
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="{1.7 if is_v2 else 1.2}" opacity="{1.0 if is_v2 else 0.85}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{9.5 if is_v2 else 8.8}" font-weight="{"700" if is_v2 else "500"}">{label} [{fpr_pct:.1f}%]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600">IELTS ESL Human False Positive Rate @ 0.50 (lower is fairer) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Humanized AI vs. ESL Macro-F1 →</text>')
    lines.append(f'<text x="518" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.2" font-weight="600" transform="rotate(-90 518 {mt + ph / 2:.1f})">Strictly OOD-6 Mean ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v2] Wrote 2-panel strictly-OOD SVG -> {out}")


if __name__ == "__main__":
    main()
