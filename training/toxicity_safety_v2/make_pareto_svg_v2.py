"""Generate a crisp 2-panel strictly-OOD SVG Pareto frontier chart for
Tamarillo/toxicity-safety-guard v2 — 100% dataset-disjoint public OOD suites ONLY:
  - Left Panel:  Public OOD-2 Mean ROC-AUC (15-Lang TextDetox OOD [n=2,250] +
                 JailbreakBench JBB-Behaviors OOD [n=200]) vs. Parameter Count (log scale)
  - Right Panel: Public OOD-2 Mean ROC-AUC vs. A100-40GB Latency @ 64 Tokens (bs=1 p50 ms)
All evaluated models run head-to-head on identical NVIDIA A100-SXM4-40GB hardware.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# (label, color, is_v2, dx_size, dy_size, dx_lat, dy_lat)
DISPLAY_CFG = {
    "tamarillo-v2-tiny-en": ("Tamarillo v2 tiny-en (32M, EN)", "#ef4444", True, 10, 4, 10, -8),
    "tamarillo-v2-small": ("Tamarillo v2 small (141M, Multi)", "#f97316", True, -196, 16, 10, 4),
    "tamarillo-v2-base": ("Tamarillo v2 base (308M, Multi)", "#eab308", True, -206, -10, 10, -4),
    "unitary-unbiased-toxic-roberta": ("Unitary RoBERTa (125M)", "#38bdf8", False, -148, 18, 10, 14),
    "unitary-multilingual-toxic-xlm-r": ("Unitary XLM-R Multi (278M)", "#22d3ee", False, -180, -8, 10, -10),
    "snlp-roberta-toxicity": ("s-nlp RoBERTa (125M)", "#a855f7", False, -148, 16, 10, 14),
    "koala-text-moderation": ("KoalaAI Moderation (139M)", "#94a3b8", False, 10, -2, 10, -8),
    "qwen3guard-gen-0.6b": ("Qwen3Guard-0.6B (596M, Gen)", "#f472b6", False, -195, -10, -198, -10),
}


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

    pts1, pts2 = [], []
    for k, m in data.items():
        if "error" in m or k not in DISPLAY_CFG:
            continue
        auc = _ood2_auc(m)
        if auc is None:
            continue
        pm = float(m.get("params_m") or 150.0)
        lat = (m.get("gpu_latency_64") or {}).get("p50_ms")
        label, color, is_v2, dxl, dyl, dxr, dyr = DISPLAY_CFG[k]
        pts1.append((k, label, pm, auc, color, is_v2, dxl, dyl))
        if lat is not None:
            pts2.append((k, label, float(lat), auc, color, is_v2, dxr, dyr))

    min_y, max_y = 0.50, 0.94
    W, H = 980, 480
    mt, ph = 84.0, 324.0
    pw = 402.0
    x_left, x_right = 68.0, 546.0

    def sy(val: float) -> float:
        t = (max(min_y, min(max_y, val)) - min_y) / (max_y - min_y)
        return mt + (1.0 - t) * ph

    min_x1, max_x1 = math.log10(22.0), math.log10(780.0)
    min_x2, max_x2 = math.log10(4.0), math.log10(900.0)

    def sx1(pm: float) -> float:
        t = (math.log10(max(22.0, min(780.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    def sx2(ms: float) -> float:
        t = (math.log10(max(4.0, min(900.0, ms))) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/toxicity-safety-guard v2 — Public OOD 2-Suite Pareto Frontier</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.2">Unweighted Mean ROC-AUC across 15-Language TextDetox OOD (n=2,250) &amp; JailbreakBench JBB-Behaviors OOD (n=200) — 100% dataset-disjoint</text>',
    ]

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. Quality vs. Parameter Count (log scale)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Smaller &amp; higher is better (Apache-2.0, llm-guard drop-in, 100%-parity ONNX)</text>')

    for yv in [0.55, 0.65, 0.75, 0.85, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 100, 300, 600]:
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
    for k, label, pm, score, color, is_v2, dx, dy in pts1:
        x, y = sx1(pm), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 4.5}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6" opacity="{"1.0" if is_v2 else "0.82"}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.2" if is_v2 else "8.6"}" font-weight="{"700" if is_v2 else "500"}">{label} [{score:.3f}]</text>')

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. Quality vs. A100-40GB Latency @ 64 Tok (log ms)</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">Faster &amp; higher is better (generative judge vs. single-pass encoders)</text>')

    for yv in [0.55, 0.65, 0.75, 0.85, 0.90]:
        yy = sy(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [5, 15, 50, 200, 600]:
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
    for k, label, lat, score, color, is_v2, dx, dy in pts2:
        x, y = sx2(lat), sy(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 if is_v2 else 4.5}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6" opacity="{"1.0" if is_v2 else "0.82"}"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.2" if is_v2 else "8.6"}" font-weight="{"700" if is_v2 else "500"}">{label} [{lat:.1f}ms]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">A100-40GB Latency @ 64 Tokens (bs=1 p50 ms, log scale) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Public OOD 2-Suite Mean ROC-AUC →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_v2] Wrote public-OOD-2 2-panel {out}")


if __name__ == "__main__":
    main()
