"""Export Tamarillo/ai-text-forensics-guard v2 (ModernBertForSequenceClassification) to FP32, safe FP16,
and Gather-only QUInt8 ONNX with strict parity gates on 16 diverse short docs and 8 long 2,048-token docs,
plus 4-length CPU latency benchmarks (64 / 512 / 1,024 / 2,048 tokens).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers import float16 as ort_float16
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SHORT_DOCS: list[str] = [
    "I grew up on a small dairy farm outside Madison, where winter mornings meant thawing frozen water troughs before the school bus arrived at 6:40.",
    "In today's rapidly evolving digital landscape, leveraging artificial intelligence plays a pivotal role in transforming modern enterprise workflows across diverse industries.",
    "The committee postponed the zoning vote after three residents pointed out that the drainage survey was missing flood-plain data from 2019.",
    "Furthermore, it is essential to underscore that sustainable urban planning encompasses a multifaceted approach balancing economic vitality with environmental stewardship.",
    "Honestly I tried baking sourdough three times last month and every loaf came out dense enough to use as a doorstop until I swapped my starter jar.",
    "In conclusion, fostering collaborative innovation empowers organizations to navigate complex global challenges and achieve enduring long-term success.",
    "Our deployment rolled back automatically at 02:14 UTC because the canary pod exhausted its file descriptor limit under bursty websocket traffic.",
    "Artificial intelligence has emerged as a transformative force, revolutionizing communication, healthcare, and education through unprecedented analytical capabilities.",
    "Studying abroad helps students learn independence, although adapting to unfamiliar academic expectations and rent costs can be stressful during the first semester.",
    "When comparing two caching strategies, consistent hashing cuts key movement dramatically whenever a node drops out of the ring during peak traffic.",
    "My bicycle chain snapped two blocks from the ferry terminal, so I ended up jogging uphill in rain boots while clutching a wet backpack.",
    "By integrating automated observability pipelines into modern cloud infrastructure, teams can proactively identify latency anomalies and optimize operational resilience.",
    "The proposed amendment directs the Department of Energy to publish quarterly grant disbursement ledgers for municipal grid-modernization projects exceeding two million dollars.",
    "While congestion charges clearly reduce downtown rush-hour queues, critics argue they disproportionately burden night-shift workers who lack reliable transit options.",
    "After swapping out the cracked silicone gasket on our espresso machine, pressure stabilized at nine bars and shot times stopped drifting by ten seconds.",
    "Ultimately, striking a thoughtful balance between rapid technological advancement and transparent regulatory governance remains critical for long-term public trust.",
]


def _softmax_p1(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return (e / np.sum(e, axis=-1, keepdims=True))[:, 1]


def _check_parity(sess: ort.InferenceSession, tok: Any, pt_model: Any, texts: list[str], max_len: int) -> dict[str, Any]:
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_token_type_ids=False, return_tensors="pt")
    with torch.no_grad():
        pt_p = _softmax_p1(pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float().cpu().numpy())
    ort_l = sess.run(["logits"], {"input_ids": enc["input_ids"].numpy().astype(np.int64), "attention_mask": enc["attention_mask"].numpy().astype(np.int64)})[0]
    ort_p = _softmax_p1(ort_l)
    return {
        "n_probes": len(texts),
        "agreement": round(float(((pt_p >= 0.5) == (ort_p >= 0.5)).mean()), 5),
        "max_abs_prob_diff": round(float(np.max(np.abs(pt_p - ort_p))), 5),
        "mean_abs_prob_diff": round(float(np.mean(np.abs(pt_p - ort_p))), 5),
    }


def _bench_cpu(sess: ort.InferenceSession, tok: Any, seq_len: int, n_runs: int) -> dict[str, Any]:
    txt = (" ".join(SHORT_DOCS[:8]) + " ") * 40
    enc = tok([txt], padding="max_length", truncation=True, max_length=seq_len, return_token_type_ids=False, return_tensors="np")
    inp = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
    for _ in range(3):
        _ = sess.run(["logits"], inp)
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], inp)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"seq_len": seq_len, "p50_ms": round(statistics.median(ts), 2), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2), "n_runs": n_runs}


def _make_sess(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    model_dir = Path(args.model_dir)
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    pt_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), attn_implementation="eager")
    if hasattr(pt_model.config, "reference_compile"):
        pt_model.config.reference_compile = False
    pt_model.eval().cpu()

    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, onnx_dir / fname)

    class _W(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    dummy = tok(SHORT_DOCS[:2], padding=True, return_token_type_ids=False, return_tensors="pt")
    fp32_path = onnx_dir / "model.onnx"
    kw: dict[str, Any] = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch_size", 1: "sequence_length"}, "attention_mask": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(_W(pt_model).eval(), (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), **kw)

    # Safe ModernBERT FP16 conversion (keeps I/O FP32)
    fp16_path = onnx_dir / "model_fp16.onnx"
    fp32_proto = onnx.load(str(fp32_path))
    fp16_proto = ort_float16.convert_float_to_float16(fp32_proto, keep_io_types=True, disable_shape_infer=True)
    onnx.save(fp16_proto, str(fp16_path))

    # Gather-only QUInt8 quantization (near-exact ModernBERT logit fidelity!)
    int8_path = onnx_dir / "model_quantized.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Gather"],
    )

    long_docs = [((t + " ") * 40)[:9500] for t in SHORT_DOCS[:8]]
    report: dict[str, Any] = {"threads": args.threads, "quantization": "Gather-only QUInt8", "artifacts": {}}
    n_short = 8 if args.smoke else 25
    n_long = 3 if args.smoke else 8

    for key, p, max_d in [("fp32", fp32_path, 1e-3), ("fp16", fp16_path, 2e-2), ("int8", int8_path, 0.05)]:
        sess = _make_sess(p, threads=args.threads)
        ps = _check_parity(sess, tok, pt_model, SHORT_DOCS, max_len=256)
        pl = _check_parity(sess, tok, pt_model, long_docs, max_len=2048)
        passed = ps["agreement"] >= 0.995 and pl["agreement"] >= 0.995 and ps["max_abs_prob_diff"] <= max_d and pl["max_abs_prob_diff"] <= max_d
        entry: dict[str, Any] = {
            "filename": f"onnx/{p.name}",
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "parity_short": ps,
            "parity_2048": pl,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_cpu(sess, tok, 64, n_short)
            entry["cpu_latency_512"] = _bench_cpu(sess, tok, 512, max(4, n_long))
            entry["cpu_latency_1024"] = _bench_cpu(sess, tok, 1024, max(3, n_long // 2))
            entry["cpu_latency_2048"] = _bench_cpu(sess, tok, 2048, max(3, n_long // 2))
        else:
            if key == "fp32":
                raise RuntimeError(f"FP32 ONNX failed parity gate: {entry}")
            p.unlink(missing_ok=True)
            entry["deleted_due_to_parity_gate"] = True
        report["artifacts"][key] = entry
        del sess

    (model_dir / "onnx_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[onnx_v2] Benchmark report:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
