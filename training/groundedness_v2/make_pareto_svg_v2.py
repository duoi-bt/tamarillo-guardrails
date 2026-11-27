"""Generate a crisp 2-panel side-by-side publication-grade SVG Pareto frontier chart for
Tamarillo/groundedness-guard v2 using ONLY strictly zero-shot OOD English suites
(SummEval, FRANK, WikiBio-GPT3 — ZERO ID-suite mixing!):
  - Left Panel A: Strictly OOD 3-Suite English Mean ROC-AUC vs. Model Size (Params, log scale)
  - Right Panel B: Strictly OOD 3-Suite English Mean ROC-AUC vs. A100 Latency @ 2,048 tokens (p50 ms)
All models evaluated with native pooling (`Top-6 LME` for Tamarillo, `max_pool` for LettuceDetect v2).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# (label, color, is_tamarillo, dx_size, dy_size, dx_lat, dy_lat)
DISPLAY_CFG = {
    "tamarillo-tiny-en-v2": ("Tamarillo tiny-en v2 (32M)", "#ef4444", True, 10, -6, 10, -6),
    "tamarillo-small-v2": ("Tamarillo small v2 (141M)", "#f97316", True, 10, 4, -155, -10),
    "tamarillo-base-v2": ("Tamarillo base v2 (308M)", "#eab308", True, -190, -10, -175, -12),
    "tamarillo-base-v1": ("Tamarillo base v1 (308M)", "#78716c", False, -185, 14, -175, 12),
    "vectara-hhem": ("Vectara HHEM (110M, TRC)", "#38bdf8", False, -130, -12, -185, 12),
    "horizon-hallucination-base": ("Horizon base (308M)", "#64748b", False, -165, 6, -155, 14),
    "lettucedect-v2-base": ("LettuceDetect v2 (308M)", "#a855f7", False, -185, 3, -175, -8),
}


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
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))["models"]

    W, H = 980, 480
    mt, ph = 84.0, 324.0
    pw = 400.0
    x_left, x_right = 68.0, 548.0
    min_y, max_y = 0.65, 0.87

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/groundedness-guard v2 — Strictly 0-Shot OOD English Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">Unweighted Mean ROC-AUC across SummEval, FRANK &amp; WikiBio-GPT3 (100% OOD; RAGTruth reported separately as ID; A100)</text>',
    ]

    # ---------- Panel A: Strictly OOD-3 vs Model Size (log scale) ----------
    min_x1, max_x1 = math.log10(22.0), math.log10(460.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(22.0, min(460.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Quality vs. Parameter Count (log scale)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Smaller &amp; higher is better (zero trust_remote_code, parity-verified ONNX)</text>')

    for yv in [0.66, 0.70, 0.74, 0.78, 0.82, 0.86]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 110, 180, 310]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    pts1 = []
    for k, m in data.items():
        if "error" in m or k not in DISPLAY_CFG:
            continue
        auc = _ood3_auc(k, m)
        if auc is None:
            continue
        pm = float(m.get("params_m") or 150.0)
        label, color, is_tam, dxl, dyl, _dxr, _dyr = DISPLAY_CFG[k]
        pts1.append((k, label, pm, auc, color, is_tam, dxl, dyl))

    par1, best1 = [], -1.0
    for p in sorted(pts1, key=lambda x: x[2]):
        if p[3] > best1:
            par1.append(p)
            best1 = p[3]
    if len(par1) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx1(p[2]):.1f},{sy(p[3]):.1f}" for p in par1)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for k, label, pm, score, color, is_tam, dx, dy in pts1:
        x, y = sx1(pm), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9.5" font-weight="{"700" if is_tam else "500"}">{label} [{score:.3f}]</text>')

    # ---------- Panel B: Strictly OOD-3 vs A100 Latency @ 2,048 tokens (ms) ----------
    min_x2, max_x2 = 18.0, 78.0

    def sx2(ms: float) -> float:
        t = (max(min_x2, min(max_x2, ms)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Quality vs. A100 Latency @ 2,048 Tok (ms)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Faster &amp; higher is better (bs=1 p50 ms on NVIDIA A100)</text>')

    for yv in [0.66, 0.70, 0.74, 0.78, 0.82, 0.86]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [20, 30, 40, 50, 60, 70]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv} ms</text>')

    pts2 = []
    for k, m in data.items():
        if "error" in m or k not in DISPLAY_CFG:
            continue
        auc = _ood3_auc(k, m)
        lat = (m.get("gpu_latency_2048") or {}).get("p50_ms")
        if auc is None or lat is None:
            continue
        label, color, is_tam, _dxl, _dyl, dxr, dyr = DISPLAY_CFG[k]
        pts2.append((k, label, float(lat), auc, color, is_tam, dxr, dyr))

    par2, best2 = [], -1.0
    for p in sorted(pts2, key=lambda x: x[2]):
        if p[3] > best2:
            par2.append(p)
            best2 = p[3]
    if len(par2) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx2(p[2]):.1f},{sy(p[3]):.1f}" for p in par2)}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.85"/>')
    for k, label, lat, score, color, is_tam, dx, dy in pts2:
        x, y = sx2(lat), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_tam else 5.0}" fill="{color}" stroke="{"#ffffff" if is_tam else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_tam else "#cbd5e1"}" font-family="system-ui,sans-serif" font-size="9.5" font-weight="{"700" if is_tam else "500"}">{label} [{lat:.0f}ms]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">A100 Latency @ 2,048 Tokens (bs=1 p50 ms) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">3-Suite Strictly OOD English Mean ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v2] Wrote strictly-OOD 2-panel {out}")


if __name__ == "__main__":
    main()
