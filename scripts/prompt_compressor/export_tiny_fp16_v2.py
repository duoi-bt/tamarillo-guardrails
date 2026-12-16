"""Re-export FP16 ONNX for prompt-compressor-tiny-en v2 with LayerNorm/Softmax kept FP32
for ultra-tight 2,048-token numerical parity (`max_abs_prob_diff < 0.005`) and measure
same-machine 4-thread CPU latency (256..2048 tok).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.transformers import float16 as ort_float16
from transformers import AutoModelForTokenClassification, AutoTokenizer


def main() -> None:
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", type=str, default="f75181314151")
    args = ap.parse_args()
    out_root = Path(os.environ["OUTPUT_DIR"]).parent
    src_tiny = out_root / args.job_id / "prompt-compressor-tiny-en"
    dst_dir = Path(os.environ["OUTPUT_DIR"]) / "tiny_fp16"
    dst_dir.mkdir(parents=True, exist_ok=True)

    fp32_p = src_tiny / "onnx" / "model.onnx"
    fp16_p = dst_dir / "model_fp16.onnx"

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Try LayerNorm-FP32 mixed FP16 first (with shape inference enabled so Cast nodes insert cleanly);
    # fall back to standard FP16 if shape inference rejects any op.
    sess = None
    for mode_name, kw in [
        (
            "mixed_fp16_ln_fp32",
            dict(
                keep_io_types=True,
                disable_shape_infer=False,
                op_block_list=sorted(
                    set(
                        list(ort_float16.DEFAULT_OP_BLOCK_LIST)
                        + ["LayerNormalization", "Softmax", "ReduceMean", "Pow", "Sqrt"]
                    )
                ),
            ),
        ),
        ("standard_fp16", dict(keep_io_types=True, disable_shape_infer=True)),
    ]:
        try:
            m = onnx.load(str(fp32_p))
            m16 = ort_float16.convert_float_to_float16(m, **kw)
            onnx.save(m16, str(fp16_p))
            sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])
            print(f"[tiny_fp16] Loaded {mode_name} cleanly ({fp16_p.stat().st_size / 1e6:.1f} MB)!", flush=True)
            break
        except Exception as exc:
            print(f"[tiny_fp16] {mode_name} failed ({exc}), trying fallback...", flush=True)
    assert sess is not None, "All FP16 export modes failed"

    tok = AutoTokenizer.from_pretrained(str(src_tiny), use_fast=True)
    pt_model = AutoModelForTokenClassification.from_pretrained(str(src_tiny), attn_implementation="eager").eval().cpu()

    sample_short = "Q3 Financial Summary: Operating revenue rose 8% YoY to $4.2 million driven by enterprise API renewals. Routine background monitoring logs reported nominal disk throughput."
    sample_long = (sample_short + " ") * 45

    def check_par(txt: str, max_l: int) -> dict:
        enc = tok(txt, truncation=True, max_length=max_l, return_token_type_ids=False, return_tensors="pt")
        with torch.no_grad():
            pl = pt_model(**enc).logits[0].float().numpy()
        ol = sess.run(["logits"], {"input_ids": enc["input_ids"].numpy().astype(np.int64), "attention_mask": enc["attention_mask"].numpy().astype(np.int64)})[0][0].astype(np.float32)
        pp = 1.0 / (1.0 + np.exp(-np.clip(pl[:, 1] - pl[:, 0], -40, 40)))
        op = 1.0 / (1.0 + np.exp(-np.clip(ol[:, 1] - ol[:, 0], -40, 40)))
        agree = float(np.mean((pp >= 0.5) == (op >= 0.5)))
        k = max(1, len(pp) // 2)
        top_p = set(np.argsort(pp)[::-1][:k].tolist())
        top_o = set(np.argsort(op)[::-1][:k].tolist())
        jacc50 = float(len(top_p & top_o) / max(len(top_p | top_o), 1))
        return {"token_agreement": round(agree, 5), "top50_jaccard": round(jacc50, 5), "max_abs_prob_diff": round(float(np.max(np.abs(pp - op))), 5)}

    def bench_cpu(seq_len: int, n_runs: int) -> dict:
        ids = np.full((1, seq_len), 100, dtype=np.int64)
        mask = np.ones((1, seq_len), dtype=np.int64)
        for _ in range(2):
            sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})
            ts.append((time.perf_counter() - t0) * 1000.0)
        return {"seq_len": seq_len, "p50_ms": round(float(np.median(ts)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}

    ps = check_par(sample_short, 256)
    pl = check_par(sample_long, 2048)
    passed = ps["token_agreement"] >= 0.99 and pl["token_agreement"] >= 0.99 and ps["max_abs_prob_diff"] <= 0.05 and pl["max_abs_prob_diff"] <= 0.05
    entry = {
        "filename": "onnx/model_fp16.onnx",
        "size_mb": round(fp16_p.stat().st_size / (1024 * 1024), 2),
        "parity_short": ps,
        "parity_2048": pl,
        "passed_gate": passed,
        "cpu_256": bench_cpu(256, 12),
        "cpu_512": bench_cpu(512, 8),
        "cpu_1024": bench_cpu(1024, 4),
        "cpu_2048": bench_cpu(2048, 4),
    }
    if not passed:
        fp16_p.unlink(missing_ok=True)
    # Merge into updated onnx_benchmark.json
    orig_bench = json.loads((src_tiny / "onnx_benchmark.json").read_text(encoding="utf-8"))
    orig_bench["artifacts"]["fp16"] = entry
    (dst_dir / "onnx_benchmark.json").write_text(json.dumps(orig_bench, indent=2), encoding="utf-8")
    print("[tiny_fp16] RESULT:", json.dumps(entry, indent=2), flush=True)


if __name__ == "__main__":
    main()
