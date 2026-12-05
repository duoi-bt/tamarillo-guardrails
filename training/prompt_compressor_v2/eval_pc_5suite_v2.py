#!/usr/bin/env python3
"""Head-to-Head 5-Suite Frozen Reader-QA Benchmark comparing:
  - Uncompressed
  - llmlingua-2-mBERT (178M)
  - llmlingua-2-XLM-R-Large (560M)
  - Tamarillo/prompt-compressor-small v1 (141M)
  - Tamarillo/prompt-compressor-tiny-en v1 (32M)
  - Tamarillo/prompt-compressor-small v2 (141M, NEW)
  - Tamarillo/prompt-compressor-tiny-en v2 (32M, NEW)
across BOTH rate=0.50 and rate=0.65 using identical frozen `microsoft/Phi-4-mini-instruct` Reader-QA!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval_pc_5suite import bench_mbert_onnx_cpu, build_5_suites, compress_contexts, eval_with_reader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-dir", type=str, required=True)
    parser.add_argument("--tiny-dir", type=str, required=True)
    parser.add_argument("--reader", type=str, default="microsoft/Phi-4-mini-instruct")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    rows = build_5_suites()
    orig_ctxs = [r["context"] for r in rows]

    report: dict[str, Any] = {
        "reader": args.reader,
        "rates": {},
        "mbert_cpu_onnx_benchmark": bench_mbert_onnx_cpu(threads=4),
    }

    for rate in (0.50, 0.65):
        print(f"\n=== Evaluating 7 Systems on 5 Frozen Zero-Touch Suites at rate={rate:.2f} ===", flush=True)
        ctxs_by_sys = {
            "uncompressed": orig_ctxs,
            "llmlingua2_mbert_178m": compress_contexts("microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank", orig_ctxs, rate, 320, 512),
            "llmlingua2_xlmr_560m": compress_contexts("microsoft/llmlingua-2-xlm-roberta-large-meetingbank", orig_ctxs, rate, 320, 512),
            "tamarillo_v1_small_141m": compress_contexts("Tamarillo/prompt-compressor-small", orig_ctxs, rate, 2400, 3584),
            "tamarillo_v1_tiny_en_32m": compress_contexts("Tamarillo/prompt-compressor-tiny-en", orig_ctxs, rate, 2400, 3584),
            "tamarillo_v2_small_141m": compress_contexts(args.small_dir, orig_ctxs, rate, 2400, 3584),
            "tamarillo_v2_tiny_en_32m": compress_contexts(args.tiny_dir, orig_ctxs, rate, 2400, 3584),
        }
        report["rates"][f"rate_{int(round(rate * 100))}"] = eval_with_reader(rows, ctxs_by_sys, args.reader)

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[eval_pc_5suite_v2] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
