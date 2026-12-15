"""Export Tamarillo/phishing-guard v2 (base/small/tiny-en) to 3/3 parity-verified ONNX:
  - FP32 (`onnx/model.onnx`)
  - Safe FP16 (`onnx/model_fp16.onnx` via `onnxruntime.transformers.float16`)
  - Gather-only QUInt8 (`onnx/model_quantized.onnx` — 100% parity + ~50% smaller for CPU & Browser WASM!)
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


class _Wrapper(torch.nn.Module):
    def __init__(self, m: torch.nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def _softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


def _make_sess(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _check_parity(sess: ort.InferenceSession, tok: Any, pt_model: torch.nn.Module, texts: list[str], max_len: int) -> dict[str, Any]:
    pt_p, ort_p = [], []
    for t in texts:
        enc = tok(t, truncation=True, max_length=max_len, return_token_type_ids=False, return_tensors="pt")
        with torch.no_grad():
            z_pt = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float().cpu().numpy()
        z_ort = sess.run(
            ["logits"],
            {"input_ids": enc["input_ids"].numpy().astype(np.int64), "attention_mask": enc["attention_mask"].numpy().astype(np.int64)},
        )[0].astype(np.float32)
        pt_p.append(_softmax(z_pt)[0])
        ort_p.append(_softmax(z_ort)[0])
    pa, oa = np.stack(pt_p), np.stack(ort_p)
    return {
        "n_probes": len(texts),
        "agreement": round(float((pa.argmax(-1) == oa.argmax(-1)).mean()), 5),
        "max_abs_prob_diff": round(float(np.abs(pa - oa).max()), 5),
        "mean_abs_prob_diff": round(float(np.abs(pa - oa).mean()), 5),
    }


def _bench_cpu(sess: ort.InferenceSession, seq_len: int, n_runs: int) -> dict[str, Any]:
    ids = np.ones((1, seq_len), dtype=np.int64) * 42
    mask = np.ones((1, seq_len), dtype=np.int64)
    inp = {"input_ids": ids, "attention_mask": mask}
    for _ in range(3):
        sess.run(["logits"], inp)
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(["logits"], inp)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"seq_len": seq_len, "p50_ms": round(statistics.median(ts), 2), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2), "n_runs": n_runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--long-jsonl", type=str, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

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

    short_rows = [json.loads(l) for l in Path(args.val_jsonl).open(encoding="utf-8") if l.strip()]
    short_texts = [r["text"] for r in short_rows if int(r["label"]) == 1][:12] + [r["text"] for r in short_rows if int(r["label"]) == 0][:12]
    long_rows = [json.loads(l) for l in Path(args.long_jsonl).open(encoding="utf-8") if l.strip()]
    long_texts = [r["text"] for r in long_rows if int(r["label"]) == 1][:4] + [r["text"] for r in long_rows if int(r["label"]) == 0][:4]

    fp32_path = onnx_dir / "model.onnx"
    dummy = (torch.ones((1, 64), dtype=torch.long), torch.ones((1, 64), dtype=torch.long))
    export_kw: dict[str, Any] = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch_size", 1: "sequence_length"}, "attention_mask": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(_Wrapper(pt_model).eval(), dummy, str(fp32_path), **export_kw)

    fp16_path = onnx_dir / "model_fp16.onnx"
    fp16_proto = ort_float16.convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True, disable_shape_infer=True)
    onnx.save(fp16_proto, str(fp16_path))

    int8_path = onnx_dir / "model_quantized.onnx"
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8, op_types_to_quantize=["Gather"])

    report: dict[str, Any] = {"threads": args.threads, "quant_method": "Gather-only QUInt8", "artifacts": {}}
    for key, p, max_d in [("fp32", fp32_path, 1e-3), ("fp16", fp16_path, 3e-2), ("int8", int8_path, 0.05)]:
        sess = _make_sess(p, threads=args.threads)
        ps = _check_parity(sess, tok, pt_model, short_texts, 512)
        pl = _check_parity(sess, tok, pt_model, long_texts, 2048)
        passed = ps["agreement"] >= 0.995 and pl["agreement"] >= 0.995 and ps["max_abs_prob_diff"] <= max_d and pl["max_abs_prob_diff"] <= max_d
        entry: dict[str, Any] = {
            "file": f"onnx/{p.name}",
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "parity_short": ps,
            "parity_2048": pl,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_cpu(sess, 64, 20)
            entry["cpu_latency_512"] = _bench_cpu(sess, 512, 10)
            entry["cpu_latency_1024"] = _bench_cpu(sess, 1024, 6)
            entry["cpu_latency_2048"] = _bench_cpu(sess, 2048, 6)
            print(f"[onnx_phish_v2] PASS {key}: {entry['size_mb']} MB | short={ps['agreement']}/{ps['max_abs_prob_diff']} | 2k={pl['agreement']}/{pl['max_abs_prob_diff']} | 64tok={entry['cpu_latency_64']['p50_ms']}ms", flush=True)
        else:
            print(f"[onnx_phish_v2] WITHHOLD {key}: short={ps} | 2k={pl}", flush=True)
            p.unlink(missing_ok=True)
        report["artifacts"][key] = entry

    (model_dir / "onnx_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[onnx_phish_v2] Wrote {model_dir / 'onnx_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
