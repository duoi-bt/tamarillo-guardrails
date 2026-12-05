"""Generate a crisp 2-panel Public Benchmarks SVG Pareto frontier chart for
Tamarillo/prompt-compressor v2 (`tiny-en` 32M + `small` 141M, Apache-2.0):
  - Panel A: 4-Public-Suite Mean @ rate=0.50 (HotpotQA + SQuAD-v2 + GSM8K + 5-Lang XQuAD; n=490)
             vs. Model Size (log params), showing v2 vs v1 vs LLMLingua-2!
  - Panel B: 3-Public-EN Mean @ rate=0.50 (HotpotQA + SQuAD-v2 + GSM8K; n=370)
             vs. Same-Machine 4-Thread FP32 CPU ONNX Latency @ 512 Tok (p50 ms)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _pub4(d: dict) -> float:
    bs = d["by_suite"]
    return sum(float(bs[k]["score"]) for k in ("ood_hotpotqa_rag", "ood_squad_v2", "ood_gsm8k_math", "ood_multilingual_xquad")) / 4.0


def _pub3_en(d: dict) -> float:
    bs = d["by_suite"]
    return sum(float(bs[k]["score"]) for k in ("ood_hotpotqa_rag", "ood_squad_v2", "ood_gsm8k_math")) / 3.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--tiny-onnx", type=str, required=True)
    parser.add_argument("--small-onnx", type=str, required=True)
    parser.add_argument("--out-svg", type=str, required=True)
    args = parser.parse_args()

    ev = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    tiny_ox = json.loads(Path(args.tiny_onnx).read_text(encoding="utf-8"))
    small_ox = json.loads(Path(args.small_onnx).read_text(encoding="utf-8"))

    r50 = ev["rates"]["rate_50"]
    uncomp_p4 = _pub4(r50["uncompressed"])
    uncomp_p3 = _pub3_en(r50["uncompressed"])

    tiny_lat512 = float(tiny_ox["artifacts"]["fp32"]["cpu_512"]["p50_ms"])
    small_lat512 = float(small_ox["artifacts"]["fp32"]["cpu_512"]["p50_ms"])
    mbert_lat512 = float(ev["mbert_cpu_onnx_benchmark"]["cpu_512"]["p50_ms"])

    W, H = 1000, 490
    mt, ph = 86.0, 324.0
    pw = 410.0
    x_left, x_right = 68.0, 554.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Tamarillo/prompt-compressor v2 — Public Benchmarks Pareto Frontier (2× Compression, rate=0.50)</text>',
        f'<text x="{W / 2:.1f}" y="44" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10.8">Frozen Reader: microsoft/Phi-4-mini-instruct | Dataset-Disjoint Public External Suites Only (Excludes Custom Agent JSON; n=490)</text>',
    ]

    # Panel A
    min_y1, max_y1 = 0.48, 0.74
    min_x1, max_x1 = math.log10(20.0), math.log10(800.0)

    def sy1(val: float) -> float:
        t = (max(min_y1, min(max_y1, val)) - min_y1) / (max_y1 - min_y1)
        return mt + (1.0 - t) * ph

    def sx1(pm: float) -> float:
        t = (math.log10(max(20.0, min(800.0, pm))) - min_x1) / (max_x1 - min_x1)
        return x_left + t * pw

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">A. 4-Public-Suite Mean vs. Parameters (log)</text>')
    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">HotpotQA + SQuAD-v2 + GSM8K (wrapped) + 5-Lang XQuAD (n=490)</text>')

    for yv in [0.50, 0.55, 0.60, 0.65, 0.70]:
        yy = sy1(yv)
        lines.append(f'<line x1="{x_left:.1f}" y1="{yy:.1f}" x2="{x_left + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_left - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [30, 60, 140, 300, 600]:
        xx = sx1(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv}M</text>')

    yu1 = sy1(uncomp_p4)
    lines.append(f'<line x1="{x_left:.1f}" y1="{yu1:.1f}" x2="{x_left + pw:.1f}" y2="{yu1:.1f}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{x_left + pw - 4:.1f}" y="{yu1 - 6:.1f}" text-anchor="end" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.5" font-weight="600">Uncompressed 4-Public Reference [{uncomp_p4:.3f}]</text>')

    pts1 = [
        ("tamarillo_v2_tiny_en_32m", "Tamarillo v2 tiny-en (32M, EN)", 32.0, _pub4(r50["tamarillo_v2_tiny_en_32m"]), "#22c55e", True, 10, -8, "start"),
        ("tamarillo_v2_small_141m", "Tamarillo v2 small (141M, Multi)", 140.6, _pub4(r50["tamarillo_v2_small_141m"]), "#10b981", True, 0, -13, "middle"),
        ("tamarillo_v1_tiny_en_32m", "v1 tiny-en", 32.0, _pub4(r50["tamarillo_v1_tiny_en_32m"]), "#64748b", False, 10, 4, "start"),
        ("tamarillo_v1_small_141m", "v1 small", 140.6, _pub4(r50["tamarillo_v1_small_141m"]), "#64748b", False, -10, -8, "end"),
        ("llmlingua2_mbert_178m", "LLMLingua-2 mBERT (178M)", 178.0, _pub4(r50["llmlingua2_mbert_178m"]), "#38bdf8", False, 10, 14, "start"),
        ("llmlingua2_xlmr_560m", "LLMLingua-2 XLM-R-L (560M)", 560.0, _pub4(r50["llmlingua2_xlmr_560m"]), "#a855f7", False, -10, -10, "end"),
    ]

    par1, best1 = [], -1.0
    for p in sorted(pts1, key=lambda x: x[2]):
        if p[3] > best1:
            par1.append(p)
            best1 = p[3]
    if len(par1) >= 2:
        lines.append(f'<polyline points="{" ".join(f"{sx1(p[2]):.1f},{sy1(p[3]):.1f}" for p in par1)}" fill="none" stroke="#22c55e" stroke-width="2.0" stroke-dasharray="5,4" opacity="0.9"/>')

    for _k, label, pm, score, color, is_v2, dx, dy, anchor in pts1:
        x, y = sx1(pm), sy1(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{7.0 if is_v2 else 4.8}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.4" if is_v2 else "8.6"}" font-weight="{"700" if is_v2 else "500"}">{label} [{score:.3f}]</text>')

    # Panel B
    min_y2, max_y2 = 0.50, 0.76
    min_x2, max_x2 = 30.0, 310.0

    def sy2(val: float) -> float:
        t = (max(min_y2, min(max_y2, val)) - min_y2) / (max_y2 - min_y2)
        return mt + (1.0 - t) * ph

    def sx2(ms: float) -> float:
        t = (max(min_x2, min(max_x2, ms)) - min_x2) / (max_x2 - min_x2)
        return x_right + t * pw

    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 22:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="13" font-weight="700">B. 3-Public-EN Mean vs. FP32 CPU ONNX @ 512 Tok</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{mt - 7:.1f}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">HotpotQA + SQuAD-v2 + GSM8K (wrapped) (n=370; 4-thread FP32 p50 ms)</text>')

    for yv in [0.52, 0.58, 0.64, 0.70, 0.75]:
        yy = sy2(yv)
        lines.append(f'<line x1="{x_right:.1f}" y1="{yy:.1f}" x2="{x_right + pw:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{x_right - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{yv:.2f}</text>')
    for xv in [50, 100, 150, 200, 250, 300]:
        xx = sx2(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt + ph:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{xv} ms</text>')

    yu2 = sy2(uncomp_p3)
    lines.append(f'<line x1="{x_right:.1f}" y1="{yu2:.1f}" x2="{x_right + pw:.1f}" y2="{yu2:.1f}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{x_right + pw - 4:.1f}" y="{yu2 - 6:.1f}" text-anchor="end" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9.5" font-weight="600">Uncompressed 3-Public-EN Reference [{uncomp_p3:.3f}]</text>')

    sp = mbert_lat512 / tiny_lat512
    pts2 = [
        ("tamarillo_v2_tiny_en_32m", f"Tamarillo v2 tiny-en ({tiny_lat512:.0f}ms)", tiny_lat512, _pub3_en(r50["tamarillo_v2_tiny_en_32m"]), "#22c55e", True, 12, -10, "start"),
        ("tamarillo_v2_small_141m", f"Tamarillo v2 small ({small_lat512:.0f}ms)", small_lat512, _pub3_en(r50["tamarillo_v2_small_141m"]), "#10b981", True, -10, -12, "end"),
        ("tamarillo_v1_tiny_en_32m", "v1 tiny-en", tiny_lat512, _pub3_en(r50["tamarillo_v1_tiny_en_32m"]), "#64748b", False, 12, 6, "start"),
        ("tamarillo_v1_small_141m", "v1 small", small_lat512, _pub3_en(r50["tamarillo_v1_small_141m"]), "#64748b", False, -10, 14, "end"),
        ("llmlingua2_mbert_178m", f"LLMLingua-2 mBERT ({mbert_lat512:.0f}ms)", mbert_lat512, _pub3_en(r50["llmlingua2_mbert_178m"]), "#38bdf8", False, -10, -10, "end"),
    ]

    x_t, y_t = sx2(tiny_lat512), sy2(_pub3_en(r50["tamarillo_v2_tiny_en_32m"]))
    gain_pts = (_pub3_en(r50["tamarillo_v2_tiny_en_32m"]) - _pub3_en(r50["llmlingua2_mbert_178m"])) * 100.0
    lines.append(f'<text x="{x_t + 12:.1f}" y="{y_t + 7:.1f}" text-anchor="start" fill="#86efac" font-family="system-ui,sans-serif" font-size="9" font-weight="600">{sp:.2f}× faster &amp; +{gain_pts:.1f} pts vs mBERT</text>')

    for _k, label, lat, score, color, is_v2, dx, dy, anchor in pts2:
        x, y = sx2(lat), sy2(score)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{7.0 if is_v2 else 4.8}" fill="{color}" stroke="{"#ffffff" if is_v2 else "#0f172a"}" stroke-width="1.6"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" fill="{"#f8fafc" if is_v2 else "#94a3b8"}" font-family="system-ui,sans-serif" font-size="{"9.4" if is_v2 else "8.6"}" font-weight="{"700" if is_v2 else "500"}">{label} [{score:.3f}]</text>')

    lines.append(f'<text x="{x_left + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">Model Size (Parameters, log scale) ←</text>')
    lines.append(f'<text x="{x_right + pw / 2:.1f}" y="{H - 18}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600">4-Thread x86 FP32 CPU ONNX Latency @ 512 Tok (p50 ms) ←</text>')
    lines.append(f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="11.5" font-weight="600" transform="rotate(-90 18 {mt + ph / 2:.1f})">Public External Reader-QA Mean @ 0.50× →</text>')
    lines.append("</svg>")

    out = Path(args.out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[pareto_pc_v2] Wrote v2 public-benchmarks 2-panel Pareto chart -> {out}", flush=True)


if __name__ == "__main__":
    main()
