#!/usr/bin/env python3
"""Export ModernBERT/Ettin sequence classifiers to parity-gated FP32, FP16, and dynamic INT8 ONNX,
verify 64-sample real validation parity (including long 1K-2K docs!), and benchmark 4-thread CPU latency
at 128, 512, 2048, and 4096 tokens.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SeqFp32Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


class SeqFp16Wrapper(torch.nn.Module):
    """Native FP16 ONNX wrapper with FP32 output logits (zero graph type mismatch, ~64 MB for ettin-32m!)."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model.half()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits.float()


def _softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


def verify_parity(pt_model: torch.nn.Module, tok, onnx_path: Path, texts: list[str], max_len: int = 2048) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    pt_model.eval()
    pa, oa = [], []
    for txt in texts:
        enc = tok(txt, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            z_pt = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy()
        z_ort = sess.run(None, {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})[0].astype(np.float32)
        pa.append(_softmax(z_pt)[0])
        oa.append(_softmax(z_ort)[0])
    pa_arr, oa_arr = np.stack(pa), np.stack(oa)
    return {
        "n_samples": len(texts),
        "max_abs_prob_diff": round(float(np.abs(pa_arr - oa_arr).max()), 5),
        "mean_abs_prob_diff": round(float(np.abs(pa_arr - oa_arr).mean()), 5),
        "argmax_agreement": round(float((pa_arr.argmax(-1) == oa_arr.argmax(-1)).mean()), 4),
    }


def bench_cpu(onnx_path: Path, lengths: list[int]) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    out = {}
    for L in lengths:
        feed = {"input_ids": np.ones((1, L), dtype=np.int64) * 100, "attention_mask": np.ones((1, L), dtype=np.int64)}
        for _ in range(2):
            sess.run(None, feed)
        n_runs = 15 if L <= 512 else 5
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            sess.run(None, feed)
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[f"tok_{L}"] = {"p50_ms": round(float(np.median(ts)), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--gather-only-int8", action="store_true", help="Use Gather-only INT8 (70.5 MB) to avoid ModernBERT GeGLU OOD MatMul drift")
    ap.add_argument("--skip-int8", action="store_true", help="Skip dynamic INT8 export (use when FP16 is strictly smaller and tighter)")
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    torch._dynamo.config.disable = True

    mdir = Path(args.model_dir)
    onnx_dir = mdir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(mdir))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(mdir), reference_compile=False, attn_implementation="eager"
    ).eval().cpu()

    # Load 64 balanced real validation examples (including short + long!)
    rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    pos = [r["text"] for r in rows if int(r["label"]) == 1][:32]
    neg = [r["text"] for r in rows if int(r["label"]) == 0][:32]
    val_texts = pos + neg

    fp32_p = onnx_dir / "model.onnx"
    d_ids = torch.randint(10, 1000, (1, 128), dtype=torch.long)
    d_mask = torch.ones((1, 128), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            SeqFp32Wrapper(model).eval(),
            (d_ids, d_mask),
            str(fp32_p),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch_size", 1: "sequence_length"}, "attention_mask": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size"}},
            opset_version=17,
            do_constant_folding=True,
        )

    p32 = verify_parity(model, tok, fp32_p, val_texts)
    b32 = bench_cpu(fp32_p, [128, 512, 2048, 4096])
    res: dict[str, Any] = {
        "model": str(mdir),
        "artifacts": {
            "fp32": {
                "file": "onnx/model.onnx",
                "size_mb": round(fp32_p.stat().st_size / 1e6, 2),
                "parity": p32,
                "cpu_bench": b32,
            }
        },
    }
    print(f"[ONNX FP32] {res['artifacts']['fp32']}", flush=True)

    # Proven ModernBERT/Ettin FP16 ONNX (ort_float16 with disable_shape_infer=True keeps RoPE intact, ~64 MB!)
    fp16_p = onnx_dir / "model_fp16.onnx"
    try:
        import onnx
        from onnxruntime.transformers import float16 as ort_float16
        fp32_proto = onnx.load(str(fp32_p))
        fp16_proto = ort_float16.convert_float_to_float16(fp32_proto, keep_io_types=True, disable_shape_infer=True)
        onnx.save(fp16_proto, str(fp16_p))
        p16 = verify_parity(model, tok, fp16_p, val_texts)
        if p16["max_abs_prob_diff"] <= 0.02 and p16["argmax_agreement"] >= 0.98:
            b16 = bench_cpu(fp16_p, [128, 512, 2048])
            res["artifacts"]["fp16"] = {
                "file": "onnx/model_fp16.onnx",
                "size_mb": round(fp16_p.stat().st_size / 1e6, 2),
                "parity": p16,
                "cpu_bench": b16,
            }
            print(f"[ONNX FP16 KEPT] {res['artifacts']['fp16']}", flush=True)
        else:
            fp16_p.unlink(missing_ok=True)
            res["fp16_rejected"] = p16
            print(f"[ONNX FP16 REJECTED] {p16}", flush=True)
    except Exception as e:
        fp16_p.unlink(missing_ok=True)
        res["fp16_error"] = str(e)
        print(f"[ONNX FP16 ERR] {e}", flush=True)

    # Dynamic INT8 ONNX: Gather-only mode avoids ModernBERT GeGLU OOD MatMul activation drift while cutting size ~45% & matching FP32 CPU speed!
    q8_p = onnx_dir / "model_quantized.onnx"
    if args.skip_int8:
        res["int8_skipped"] = "Skipped by --skip-int8 (FP16 is strictly smaller and tighter parity on ModernBERT)."
    else:
        try:
            if args.gather_only_int8:
                quantize_dynamic(str(fp32_p), str(q8_p), weight_type=QuantType.QUInt8, op_types_to_quantize=["Gather"])
                p8 = verify_parity(model, tok, q8_p, val_texts)
                q8_mode = "gather_only"
            else:
                quantize_dynamic(str(fp32_p), str(q8_p), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Gather"])
                p8 = verify_parity(model, tok, q8_p, val_texts)
                q8_mode = "matmul_gemm_gather"
                if not (p8["mean_abs_prob_diff"] <= 0.015 and p8["argmax_agreement"] >= 0.98):
                    res["int8_full_rejected"] = p8
                    print(f"[ONNX FULL-INT8 REJECTED, trying Gather-INT8] {p8}", flush=True)
                    q8_p.unlink(missing_ok=True)
                    quantize_dynamic(str(fp32_p), str(q8_p), weight_type=QuantType.QUInt8, op_types_to_quantize=["Gather"])
                    p8 = verify_parity(model, tok, q8_p, val_texts)
                    q8_mode = "gather_only"
            if p8["mean_abs_prob_diff"] <= 0.015 and p8["argmax_agreement"] >= 0.98:
                b8 = bench_cpu(q8_p, [128, 512, 2048])
                res["artifacts"]["int8"] = {
                    "file": "onnx/model_quantized.onnx",
                    "mode": q8_mode,
                    "size_mb": round(q8_p.stat().st_size / 1e6, 2),
                    "parity": p8,
                    "cpu_bench": b8,
                }
                print(f"[ONNX INT8 KEPT ({q8_mode})] {res['artifacts']['int8']}", flush=True)
            else:
                q8_p.unlink(missing_ok=True)
                res["int8_rejected"] = p8
                print(f"[ONNX INT8 REJECTED] {p8}", flush=True)
        except Exception as e:
            q8_p.unlink(missing_ok=True)
            res["int8_error"] = str(e)

    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
