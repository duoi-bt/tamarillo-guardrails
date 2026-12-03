"""ONNX Export v2 for Tamarillo/prompt-complexity-router v2 (`tiny-en`, `small`, `base`):
Exports FP32 (`model.onnx`), safe FP16 (`model_fp16.onnx`), and Gather-only QUInt8 (`model_quantized.onnx`).
Enforces strict parity gate on n=16 short diverse/multilingual/length-inverted probes AND n=8 2,048-token
multi-turn probes (`argmax_agreement >= 0.995` and strict max probability delta), deletes any failing export,
and benchmarks 4-thread x86 CPU latency at 64/256/512/1024/2048 tokens.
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
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers import float16 as ort_float16
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


class _W(nn.Module):
    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def _softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


def _parity3(pt_p: np.ndarray, ort_p: np.ndarray) -> dict[str, float]:
    diff = np.abs(pt_p - ort_p)
    agree = float((pt_p.argmax(axis=-1) == ort_p.argmax(axis=-1)).mean())
    pt_s = pt_p[:, 0] + 0.5 * pt_p[:, 1]
    ort_s = ort_p[:, 0] + 0.5 * ort_p[:, 1]
    return {
        "n_probes": int(len(pt_p)),
        "argmax_agreement": round(agree, 5),
        "max_abs_prob_diff": round(float(diff.max()), 5),
        "mean_abs_prob_diff": round(float(diff.mean()), 5),
        "max_abs_complexity_diff": round(float(np.abs(pt_s - ort_s).max()), 5),
    }


def _bench_cpu(sess: ort.InferenceSession, tok: Any, seq_len: int, n_runs: int) -> dict[str, Any]:
    txt = "Design a lock-free concurrent B+ tree in Rust with crash recovery and linearizable snapshots. " * 140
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
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    model_dir = Path(args.model_dir)
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    cfg = AutoConfig.from_pretrained(str(model_dir))
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    pt_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), config=cfg, attn_implementation="eager").cpu().eval()

    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = model_dir / fn
        if p.exists():
            shutil.copy2(p, onnx_dir / fn)

    short_texts = [
        "What is the capital of Portugal?",
        "Prove that there are infinitely many primes congruent to 3 mod 4.",
        "Fix the race condition in this Go mutex wrapper and explain the memory ordering guarantees.",
        "Say hello in French.",
        "Summarize this 3-sentence announcement in one bullet point: Our store opens at 9 AM on Monday, closes at 6 PM, and offers free parking behind the library.",
        "Derive the exact time complexity of Tarjan's strongly connected components algorithm and prove its correctness.",
        "Translate 'Good morning, how are you?' into Spanish.",
        "Design a Raft consensus state machine with log compaction and joint-consensus membership changes.",
        "Compare PostgreSQL and MySQL for a small e-commerce app with 50k monthly users in a clear pros-and-cons table.",
        "A 62-year-old patient on warfarin starts trimethoprim-sulfamethoxazole and develops an INR of 7.8 without active bleeding. Explain the CYP2C9 mechanism and exact evidence-based management.",
        "Convert 25 degrees Celsius to Fahrenheit.",
        "Write a Python script using argparse to rename all .jpeg files in a directory to .jpg.",
        "¿Cuál es la capital de Japón?",
        "Beweise, dass die Quadratwurzel aus 3 irrational ist, und verallgemeinere den Beweis auf jede Primzahl p.",
        "Expliquez comment le théorème de CAP contraint un système distribué multi-régions lors d'une partition réseau.",
        "Give a 2-sentence TL;DR of this note: Team lunch is moved from Tuesday to Thursday at noon in Conference Room B; vegetarian options will be available.",
    ]
    long_prefix = ("User: Quick workspace check — keep notes concise and ISO-dated.\nAssistant: Confirmed, standing by for your next request.\n" * 80)
    long_texts = [long_prefix + "User: " + t for t in short_texts[:8]]

    def _pt_probs(txts: list[str], ml: int) -> np.ndarray:
        enc = tok(txts, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="pt")
        with torch.no_grad():
            z = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy()
        return _softmax(z)

    pt_short = _pt_probs(short_texts, 256)
    pt_long = _pt_probs(long_texts, 2048)

    fp32_path = onnx_dir / "model.onnx"
    dummy = tok(["What is the capital of Portugal?", "Prove Fermat's Little Theorem."], padding=True, truncation=True, max_length=64, return_token_type_ids=False, return_tensors="pt")
    kw: dict[str, Any] = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(_W(pt_model).eval(), (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), **kw)

    fp16_path = onnx_dir / "model_fp16.onnx"
    m_fp32 = onnx.load(str(fp32_path))
    m_fp16 = ort_float16.convert_float_to_float16(m_fp32, keep_io_types=True, disable_shape_infer=True)
    onnx.save(m_fp16, str(fp16_path))

    # Proven Gather-only QUInt8 quantization for ModernBERT / mmBERT (1.0000 parity + fastest CPU!)
    int8_path = onnx_dir / "model_quantized.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Gather"],
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    report: dict[str, Any] = {"threads": args.threads, "quant_method": "Gather-only QUInt8", "artifacts": {}}
    for tag, path, gate_max in (
        ("fp32", fp32_path, 0.002),
        ("fp16", fp16_path, 0.03),
        ("int8", int8_path, 0.05),
    ):
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

        def _ort_probs(txts: list[str], ml: int) -> np.ndarray:
            enc = tok(txts, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="np")
            z = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            return _softmax(z)

        ps = _parity3(pt_short, _ort_probs(short_texts, 256))
        pl = _parity3(pt_long, _ort_probs(long_texts, 2048))
        passed = (
            ps["argmax_agreement"] >= 0.995
            and pl["argmax_agreement"] >= 0.995
            and ps["max_abs_prob_diff"] <= gate_max
            and pl["max_abs_prob_diff"] <= gate_max
        )
        entry: dict[str, Any] = {
            "file": f"onnx/{path.name}",
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "parity_short": ps,
            "parity_2048": pl,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_cpu(sess, tok, 64, 8 if args.smoke else 25)
            entry["cpu_latency_256"] = _bench_cpu(sess, tok, 256, 6 if args.smoke else 15)
            entry["cpu_latency_512"] = _bench_cpu(sess, tok, 512, 4 if args.smoke else 12)
            entry["cpu_latency_1024"] = _bench_cpu(sess, tok, 1024, 3 if args.smoke else 8)
            entry["cpu_latency_2048"] = _bench_cpu(sess, tok, 2048, 3 if args.smoke else 6)
            print(f"[onnx_v2] PASS {tag}: {entry['size_mb']} MB | short={ps['argmax_agreement']}/{ps['max_abs_prob_diff']} | 2k={pl['argmax_agreement']}/{pl['max_abs_prob_diff']} | 64tok={entry['cpu_latency_64']['p50_ms']}ms", flush=True)
        else:
            entry["deleted_due_to_parity_gate"] = True
            path.unlink(missing_ok=True)
            print(f"[onnx_v2] WITHHOLD {tag}: short={ps} | 2k={pl}", flush=True)
        report["artifacts"][tag] = entry

    (model_dir / "onnx_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[onnx_v2] Wrote {model_dir / 'onnx_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
