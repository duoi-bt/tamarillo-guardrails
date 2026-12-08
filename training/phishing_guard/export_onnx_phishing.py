"""Export Tamarillo/phishing-guard models to FP32, LayerNorm-FP32 mixed FP16, and parity+speed-gated Gather-INT8 ONNX.

Verifies parity on BOTH short (<=512 tok) AND long (2,048 tok) inputs, and benchmarks exact 4-thread x86 CPU
latency across 64, 256, 512, and 2,048 tokens (candidly exposing quadratic attention scaling!).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SeqClsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def _softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


def verify_parity(pt_model: torch.nn.Module, tok: Any, onnx_path: Path, texts: list[str], max_len: int) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    pt_probs, ort_probs = [], []
    pt_model.eval()
    for t in texts:
        enc = tok(t, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            z_pt = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy()
        z_ort = sess.run(
            None,
            {"input_ids": enc["input_ids"].numpy().astype(np.int64), "attention_mask": enc["attention_mask"].numpy().astype(np.int64)},
        )[0].astype(np.float32)
        pt_probs.append(_softmax(z_pt)[0])
        ort_probs.append(_softmax(z_ort)[0])
    pa = np.stack(pt_probs)
    oa = np.stack(ort_probs)
    return {
        "n": len(texts),
        "max_len": max_len,
        "argmax_agreement": round(float((pa.argmax(-1) == oa.argmax(-1)).mean()), 4),
        "max_abs_prob_diff": round(float(np.abs(pa - oa).max()), 5),
        "mean_abs_prob_diff": round(float(np.abs(pa - oa).mean()), 5),
    }


def bench_cpu_lengths(onnx_path: Path, seq_lens: list[int], n_warmup: int = 3, n_runs: int = 15) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    out: dict[str, Any] = {}
    for L in seq_lens:
        ids = np.ones((1, L), dtype=np.int64) * 42
        mask = np.ones((1, L), dtype=np.int64)
        for _ in range(n_warmup):
            sess.run(None, {"input_ids": ids, "attention_mask": mask})
        runs = 10 if L >= 2048 else n_runs
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {"input_ids": ids, "attention_mask": mask})
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[str(L)] = {"p50_ms": round(float(np.median(ts)), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--long-jsonl", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    model_dir = Path(args.model_dir)
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    try:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), attn_implementation="eager", reference_compile=False).eval().cpu()
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), attn_implementation="eager").eval().cpu()
    wrapper = SeqClsWrapper(model).eval()

    with Path(args.val_jsonl).open(encoding="utf-8") as fh:
        short_rows = [json.loads(l) for l in fh if l.strip()]
    short_texts = [r["text"] for r in short_rows if int(r["label"]) == 1][:24] + [r["text"] for r in short_rows if int(r["label"]) == 0][:24]
    with Path(args.long_jsonl).open(encoding="utf-8") as fh:
        long_rows = [json.loads(l) for l in fh if l.strip()]
    long_texts = [r["text"] for r in long_rows[:12]]

    fp32_path = onnx_dir / "model.onnx"
    dummy_ids = torch.ones((1, 64), dtype=torch.long)
    dummy_mask = torch.ones((1, 64), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

    seq_lens = [64, 256, 512, 2048]
    p32_s = verify_parity(model, tok, fp32_path, short_texts, 512)
    p32_l = verify_parity(model, tok, fp32_path, long_texts, 2048)
    b32 = bench_cpu_lengths(fp32_path, seq_lens)
    res: dict[str, Any] = {
        "model": str(model_dir),
        "artifacts": {
            "fp32": {
                "file": "onnx/model.onnx",
                "size_mb": round(fp32_path.stat().st_size / 1e6, 2),
                "parity_short": p32_s,
                "parity_long_2048": p32_l,
                "cpu_bench": b32,
            }
        },
    }
    print(f"[onnx] FP32 ({res['artifacts']['fp32']['size_mb']} MB): short={p32_s} long={p32_l} cpu={b32}", flush=True)

    # LayerNorm-FP32 mixed FP16 (safe for ModernBERT/Ettin @ 2,048 tok!)
    fp16_path = onnx_dir / "model_fp16.onnx"
    try:
        m_onnx = onnx.load(str(fp32_path))
        try:
            m16 = float16.convert_float_to_float16(
                m_onnx,
                keep_io_types=True,
                disable_shape_infer=False,
                op_block_list=["LayerNormalization", "SimplifiedLayerNormalization", "SkipLayerNormalization", "Softmax", "ReduceMean", "Pow", "Sqrt", "Div"],
            )
            onnx.save(m16, str(fp16_path))
            p16_s = verify_parity(model, tok, fp16_path, short_texts, 512)
            p16_l = verify_parity(model, tok, fp16_path, long_texts, 2048)
        except Exception:
            m16 = float16.convert_float_to_float16(m_onnx, keep_io_types=True, disable_shape_infer=True)
            onnx.save(m16, str(fp16_path))
            p16_s = verify_parity(model, tok, fp16_path, short_texts, 512)
            p16_l = verify_parity(model, tok, fp16_path, long_texts, 2048)

        if p16_s["argmax_agreement"] >= 0.99 and p16_l["argmax_agreement"] >= 0.99 and max(p16_s["max_abs_prob_diff"], p16_l["max_abs_prob_diff"]) <= 0.03:
            b16 = bench_cpu_lengths(fp16_path, seq_lens)
            res["artifacts"]["fp16"] = {
                "file": "onnx/model_fp16.onnx",
                "size_mb": round(fp16_path.stat().st_size / 1e6, 2),
                "parity_short": p16_s,
                "parity_long_2048": p16_l,
                "cpu_bench": b16,
            }
            print(f"[onnx] FP16 KEPT ({res['artifacts']['fp16']['size_mb']} MB): short={p16_s} long={p16_l}", flush=True)
        else:
            fp16_path.unlink(missing_ok=True)
            res["fp16_rejected"] = {"short": p16_s, "long": p16_l}
            print(f"[onnx] FP16 REJECTED: {res['fp16_rejected']}", flush=True)
    except Exception as e:
        fp16_path.unlink(missing_ok=True)
        res["fp16_error"] = str(e)

    # Gather-INT8 dynamic quantization (kept ONLY if high parity AND faster than FP32 on 256-tok CPU!)
    q8_path = onnx_dir / "model_quantized.onnx"
    try:
        quantize_dynamic(
            str(fp32_path),
            str(q8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        )
        p8_s = verify_parity(model, tok, q8_path, short_texts, 512)
        p8_l = verify_parity(model, tok, q8_path, long_texts, 2048)
        b8 = bench_cpu_lengths(q8_path, seq_lens)
        if p8_s["argmax_agreement"] >= 0.98 and p8_l["argmax_agreement"] >= 0.95 and b8["256"]["p50_ms"] < b32["256"]["p50_ms"]:
            res["artifacts"]["int8"] = {
                "file": "onnx/model_quantized.onnx",
                "size_mb": round(q8_path.stat().st_size / 1e6, 2),
                "parity_short": p8_s,
                "parity_long_2048": p8_l,
                "cpu_bench": b8,
            }
            print(f"[onnx] INT8 KEPT ({res['artifacts']['int8']['size_mb']} MB): short={p8_s} long={p8_l} cpu={b8}", flush=True)
        else:
            q8_path.unlink(missing_ok=True)
            res["int8_rejected"] = {"short": p8_s, "long": p8_l, "cpu_256": b8["256"]}
            print(f"[onnx] INT8 REJECTED: {res['int8_rejected']}", flush=True)
    except Exception as e:
        q8_path.unlink(missing_ok=True)
        res["int8_error"] = str(e)

    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
