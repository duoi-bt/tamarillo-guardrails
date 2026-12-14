"""Generate a crisp 2-panel publication-grade SVG Pareto frontier chart for
Tamarillo/groundedness-guard v3:
  - Left Panel A: Strictly OOD 3-Suite English Mean ROC-AUC (SummEval, FRANK, WikiBio-GPT3) vs. Model Size (log scale)
  - Right Panel B: 14-Language PsiloQA Char-Span F1 (ID for Tamarillo; OOD for LettuceDetect v2) vs. Model Size (log scale)
All values dynamically read from merged eval JSONs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _native_suites(model_key: str, m: dict[str, Any]) -> dict[str, Any]:
    if model_key.startswith("tamarillo-"):
        return m.get("suites_topk_lme") or m.get("suites") or {}
    return m.get("suites") or {}


def _ood3_auc(model_key: str, m: dict[str, Any]) -> float | None:
    su = _native_suites(model_key, m)
    vals = [
        (su.get("ood_summeval") or {}).get("roc_auc"),
        (su.get("ood_frank") or {}).get("roc_auc"),
        (su.get("ood_wikibio_gpt3") or {}).get("roc_auc"),
    ]
    clean = [float(v) for v in vals if v is not None]
    return (sum(clean) / len(clean)) if len(clean) == 3 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--span-eval-json", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    eval_models = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]
    span_models = json.loads(Path(args.span_eval_json).read_text(encoding="utf-8"))["models"]

    has_base_v3 = "tamarillo-base-v3" in eval_models
    base_key = "tamarillo-base-v3" if has_base_v3 else "tamarillo-base-v2"
    base_lbl = "Tamarillo base v3 (308M)" if has_base_v3 else "Tamarillo base v2 (308M)"

    # (label, color, is_tamarillo, dx_a, dy_a, dx_b, dy_b)
    cfg_a = {
        "tamarillo-tiny-en-v2": ("Tamarillo tiny-en v2 (32M)", "#ef4444", True, 10, -6),
        "tamarillo-small-v3": ("Tamarillo small v3 (141M)", "#f97316", True, 10, -8),
        "tamarillo-small-v2": ("Tamarillo small v2 (141M)", "#9a3412", False, 10, 14),
        base_key: (base_lbl, "#eab308", True, -195, -10),
        "vectara-hhem": ("Vectara HHEM (110M, TRC)", "#38bdf8", False, -125, -12),
        "horizon-hallucination-base": ("Horizon base (308M)", "#64748b", False, -170, 12),
        "lettucedect-v2-base": ("LettuceDetect v2 (308M)", "#a855f7", False, -190, 4),
    }
    if has_base_v3:
        cfg_a["tamarillo-base-v2"] = ("Tamarillo base v2 (308M)", "#78716c", False, -195, 16)

    cfg_b = {
        "tamarillo-small-v3": ("Tamarillo small v3 (141M)", 140.6, "#f97316", True, 10, -8),
        "tamarillo-small-v2": ("Tamarillo small v2 (141M)", 140.6, "#9a3412", False, 10, 12),
        base_key: (base_lbl, 307.5, "#eab308", True, -195, -10),
        "lettucedect-v2-base": ("LettuceDetect v2 (308M, OOD)", 307.5, "#a855f7", False, -210, 14),
    }
    if has_base_v3:
        cfg_b["tamarillo-base-v2"] = ("Tamarillo base v2 (308M)", 307.5, "#78716c", False, -195, 4)

    W, H = 980, 480
    mt, ph = 84.0, 324.0
    pw = 400.0
    x_left, x_right = 68.0, 548.0

    min_x, max_x = math.log10(22.0), math.log10(460.0)

    def sx(x0: float, pm: float) -> float:
        t = (math.log10(max(22.0, min(460.0, pm))) - min_x) / (max_x - min_x)
        return x0 + t * pw

    def sy(val: float, lo: float, hi: float) -> float:
        t = (max(lo, min(hi, val)) - lo) / (hi - lo)
        return mt + (1.0 - t) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/groundedness-guard v3 — OOD Detection &amp; 14-Lang Span-F1 Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">Apache-2.0, zero trust_remote_code, parity-verified ONNX (native pooling: Top-6 LME for Tamarillo, max-pool for LettuceDetect v2)</text>',
    ]

    # ---------- Panel A: Strictly OOD-3 English Mean ROC-AUC vs Params ----------
    lo_a, hi_a = 0.68, 0.87
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Strictly 0-Shot OOD-3 Mean AUC vs. Params</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">SummEval + FRANK + WikiBio-GPT3 (100% OOD; RAGTruth reported separately)</text>')

    for yv in [0.70, 0.74, 0.78, 0.82, 0.86]:
        yy = sy(yv, lo_a, hi_a)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 110, 180, 310]:
        xx = sx(x_left, xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    pts_a = []
    for k, (label, color, is_tam, dx, dy) in cfg_a.items():
        m = eval_models.get(k)
        if not m or "error" in m:
            continue
        auc = _ood3_auc(k, m)
        if auc is None:
            continue
        pm = float(m.get("params_m") or 150.0)
        pts_a.append((k, label, pm, auc, color, is_tam, dx, dy))

    par_a, best_a = [], -1.0
    for p in sorted(pts_a, key=lambda x: x[2]):
        if p[3] > best_a:
            par_a.append(p)
            best_a = p[3]
    if len(par_a) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx(x_left, p[2]):.1f},{sy(p[3], lo_a, hi_a):.1f}" for p in par_a)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for _k, label, pm, score, color, is_tam, dx, dy in pts_a:
        x, y = sx(x_left, pm), sy(score, lo_a, hi_a)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9.5" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    # ---------- Panel B: 14-Language PsiloQA Char-Span F1 vs Params ----------
    lo_b, hi_b = 0.36, 0.66
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. 14-Language PsiloQA Char-Span F1 vs. Params</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Exact gold char-span F1 @ 0.50 (n=1,795; ID for Tamarillo, OOD for LettuceDetect)</text>')

    for yv in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        yy = sy(yv, lo_b, hi_b)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 110, 180, 310]:
        xx = sx(x_right, xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    pts_b = []
    for k, (label, pm, color, is_tam, dx, dy) in cfg_b.items():
        sm = span_models.get(k)
        if not sm:
            continue
        f1 = (sm.get("overall") or {}).get("char_f1")
        if f1 is None:
            continue
        pts_b.append((k, label, pm, float(f1), color, is_tam, dx, dy))

    par_b, best_b = [], -1.0
    for p in sorted(pts_b, key=lambda x: x[2]):
        if p[3] > best_b:
            par_b.append(p)
            best_b = p[3]
    if len(par_b) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx(x_right, p[2]):.1f},{sy(p[3], lo_b, hi_b):.1f}" for p in par_b)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for _k, label, pm, score, color, is_tam, dx, dy in pts_b:
        x, y = sx(x_right, pm), sy(score, lo_b, hi_b)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9.5" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">3-Suite Strictly OOD Mean ROC-AUC →</text>')
    lines.append(f'<text x="498" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 498 {mt + ph / 2:.1f})">14-Lang PsiloQA Char-Span F1 →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v3] Wrote 2-panel {out}")


if __name__ == "__main__":
    main()
