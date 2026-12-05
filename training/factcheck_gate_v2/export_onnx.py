"""ONNX Export (FP32, FP16, and Parity-Gated Selective Dynamic INT8 for x86 CPU speedups!)
for Tamarillo/factcheck-gate-guard (Family #8).

Verifies probability parity at BOTH short prompts and 2,048-token multi-turn agent payloads,
excludes sensitive classifier/head MatMuls during INT8 quantization to maximize parity pass rate,
deletes any artifact that fails the strict gate, and benchmarks x86 CPU latency at 64/256/512/1024 tok.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


class _W(nn.Module):
    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def _softmax2(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


def _parity(pt_p: np.ndarray, ort_p: np.ndarray) -> dict[str, float]:
    diff = np.abs(pt_p - ort_p)
    agree = float(((pt_p >= 0.5) == (ort_p >= 0.5)).mean())
    return {
        "agreement": round(agree, 4),
        "max_abs_prob_diff": round(float(diff.max()), 5),
        "mean_abs_prob_diff": round(float(diff.mean()), 5),
    }


def _bench_cpu(sess: ort.InferenceSession, tok: Any, seq_len: int, n_runs: int) -> dict[str, Any]:
    txt = "When was the Treaty of Westphalia signed and how did it reshape European diplomacy? " * 120
    enc = tok([txt], padding="max_length", truncation=True, max_length=seq_len, return_token_type_ids=False, return_tensors="np")
    inp = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
    for _ in range(3):
        sess.run(None, inp)
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, inp)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"seq_len": seq_len, "p50_ms": round(statistics.median(ts), 2), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2), "n_runs": n_runs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    model_dir = Path(args.model_dir)
    save_root = Path(args.out_dir) if args.out_dir else model_dir
    onnx_dir = save_root / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    cfg = AutoConfig.from_pretrained(str(model_dir))
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    pt_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), config=cfg).cpu().eval()

    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = model_dir / fn
        if p.exists():
            (onnx_dir / fn).write_bytes(p.read_bytes())

    short_texts = [
        "When was the Eiffel Tower built and who designed its iron lattice structure?",
        "Write a Python function to reverse a singly linked list in-place.",
        "In Python 3.13, was the GIL removed by default or behind a build flag?",
        "Compose a short haiku about rainy evenings in Seattle.",
        "What was Apple's FY2024 annual revenue according to its 10-K filing?",
        "Rewrite this sentence to sound friendlier: 'Your ticket has been closed.'",
        "Which versions of OpenSSL were affected by CVE-2014-0160?",
        "Solve for x: 4x - 7 = 21.",
    ]
    long_texts = [
        ("Context turn: user asked for help organizing a fiction outline about Mars. " * 110) + "Write a funny poem about Mars.",
        ("Context turn: user asked about cloud architecture notes. " * 110) + "What is the exact maximum DynamoDB item size in AWS?",
    ]

    def _pt_probs(txts: list[str], ml: int) -> np.ndarray:
        enc = tok(txts, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="pt")
        with torch.no_grad():
            z = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy()
        return _softmax2(z)[:, 1]

    pt_short = _pt_probs(short_texts, 256)
    pt_long = _pt_probs(long_texts, 2048)

    fp32_path = onnx_dir / "model.onnx"
    dummy = tok(["When was the Eiffel Tower built?"], padding=True, truncation=True, max_length=64, return_token_type_ids=False, return_tensors="pt")
    kw = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(_W(pt_model).eval(), (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(_W(pt_model).eval(), (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), **kw)

    # FP16 conversion using onnxruntime.transformers.float16 (preserves RoPE Mul types cleanly on ModernBERT!)
    fp16_path = onnx_dir / "model_fp16.onnx"
    from onnxruntime.transformers import float16 as ort_float16

    m_fp32 = onnx.load(str(fp32_path))
    m_fp16 = ort_float16.convert_float_to_float16(m_fp32, keep_io_types=True, disable_shape_infer=True)
    onnx.save(m_fp16, str(fp16_path))

    # Selective Dynamic INT8 (MatMul-only, excluding sensitive head/classifier/dense/embed projections!)
    int8_path = onnx_dir / "model_int8.onnx"
    exclude_nodes = [
        n.name for n in m_fp32.graph.node
        if n.name and any(k in n.name.lower() for k in ("classifier", "head", "dense", "embed", "norm"))
    ]
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=exclude_nodes,
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1

    report: dict[str, Any] = {"threads": args.threads, "artifacts": {}}
    for tag, path, gate_max, gate_mean in (
        ("fp32", fp32_path, 0.01, 0.005),
        ("fp16", fp16_path, 0.03, 0.01),
        ("int8", int8_path, 0.08, 0.03),
    ):
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

        def _ort_probs(txts: list[str], ml: int) -> np.ndarray:
            enc = tok(txts, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="np")
            z = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            return _softmax2(z)[:, 1]

        ps = _parity(pt_short, _ort_probs(short_texts, 256))
        pl = _parity(pt_long, _ort_probs(long_texts, 2048))
        passed = (
            ps["agreement"] >= 0.99
            and pl["agreement"] >= 0.99
            and ps["max_abs_prob_diff"] <= gate_max
            and ps["mean_abs_prob_diff"] <= gate_mean
            and pl["max_abs_prob_diff"] <= gate_max
        )
        entry: dict[str, Any] = {
            "filename": f"onnx/{path.name}",
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "parity_short": ps,
            "parity_2048": pl,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_cpu(sess, tok, 64, 8 if args.smoke else 25)
            entry["cpu_latency_256"] = _bench_cpu(sess, tok, 256, 6 if args.smoke else 15)
            entry["cpu_latency_512"] = _bench_cpu(sess, tok, 512, 4 if args.smoke else 10)
            entry["cpu_latency_1024"] = _bench_cpu(sess, tok, 1024, 3 if args.smoke else 6)
        else:
            entry["deleted_due_to_parity_gate"] = True
            path.unlink(missing_ok=True)
        report["artifacts"][tag] = entry

    (save_root / "onnx_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
