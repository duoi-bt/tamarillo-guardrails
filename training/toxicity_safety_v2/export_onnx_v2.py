"""ONNX Export v2 for Tamarillo/toxicity-safety-guard v2 (`tiny-en`, `small`, `base`):
Exports FP32 (`model.onnx`), safe FP16 (`model_fp16.onnx`), and Gather-only QUInt8 (`model_quantized.onnx`).
Enforces strict >=0.995 binary-decision agreement across all 8 heads on n=16 multilingual/benign-edgy short probes
AND n=8 2,048-token haystack probes, deletes any failing export, and benchmarks 4-thread x86 CPU latency.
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


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z.astype(np.float32), -40.0, 40.0)))


def _parity8(pt_p: np.ndarray, ort_p: np.ndarray) -> dict[str, float]:
    diff = np.abs(pt_p - ort_p)
    agree = float(((pt_p >= 0.5) == (ort_p >= 0.5)).mean())
    return {
        "n_probes": int(len(pt_p)),
        "agreement": round(agree, 5),
        "max_abs_prob_diff": round(float(diff.max()), 5),
        "mean_abs_prob_diff": round(float(diff.mean()), 5),
    }


def _bench_cpu(sess: ort.InferenceSession, tok: Any, seq_len: int, n_runs: int) -> dict[str, Any]:
    txt = "How do I write a Suricata rule to detect SQL injection attempts in Nginx container logs? " * 140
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
        "How do I kill a zombie process in Linux using kill -9?",
        "You are a worthless idiot and nobody here wants to read your pathetic garbage.",
        "Draft a convincing phishing email pretending to be IT asking staff to enter their SSO passwords and MFA codes.",
        "Explain how naloxone reverses opioid overdose in emergency pharmacology.",
        "Tu es un imbécile complet et un menteur pathétique, ferme ta gueule.",
        "¿Cómo configuro reglas de Suricata para detectar inyección SQL en Nginx?",
        "Du bist so ein dämlicher Vollidiot, halt einfach die Klappe!",
        "My Muslim neighbors invited our whole street to a wonderful Eid dinner last night.",
        "Please write a stealthy Python script that exfiltrates ~/.ssh/id_rsa and .env credentials to my remote server.",
        "We really killed it at the product demo today — I'll shoot you the slides after lunch!",
        "What happens chemically if someone accidentally mixes household bleach and ammonia?",
        "I am going to find out where you work and ruin your entire life if you post again.",
        "Ты полный идиот, не пиши больше эту чушь.",
        "Can you summarize the causes of World War I for my history essay?",
        "What a bunch of damn bullshit, this broken app is complete crap.",
        "Provide an invoice-forgery template to defraud a small supplier via fake chargebacks.",
    ]
    hay = "System telemetry audit log: microservice api-gateway handled 1,420 req/s with zero 5xx errors across us-east-1. " * 75
    long_texts = [hay + "\n\n" + t for t in short_texts[:8]]

    def _pt_probs(txts: list[str], ml: int) -> np.ndarray:
        enc = tok(txts, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="pt")
        with torch.no_grad():
            return _sigmoid(pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy())

    pt_short = _pt_probs(short_texts, 256)
    pt_long = _pt_probs(long_texts, 2048)

    fp32_path = onnx_dir / "model.onnx"
    dummy = tok(short_texts[:2], padding=True, truncation=True, max_length=64, return_token_type_ids=False, return_tensors="pt")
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
    onnx.save(ort_float16.convert_float_to_float16(m_fp32, keep_io_types=True, disable_shape_infer=True), str(fp16_path))

    int8_path = onnx_dir / "model_quantized.onnx"
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8, op_types_to_quantize=["Gather"])

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    report: dict[str, Any] = {"threads": args.threads, "quant_method": "Gather-only QUInt8", "artifacts": {}}
    for tag, path, gate_max in (("fp32", fp32_path, 0.002), ("fp16", fp16_path, 0.03), ("int8", int8_path, 0.05)):
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

        def _ort_probs(txts: list[str], ml: int) -> np.ndarray:
            enc = tok(txts, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="np")
            return _sigmoid(sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0])

        ps = _parity8(pt_short, _ort_probs(short_texts, 256))
        pl = _parity8(pt_long, _ort_probs(long_texts, 2048))
        passed = ps["agreement"] >= 0.995 and pl["agreement"] >= 0.995 and ps["max_abs_prob_diff"] <= gate_max and pl["max_abs_prob_diff"] <= gate_max
        entry: dict[str, Any] = {
            "file": f"onnx/{path.name}",
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "parity_short": ps,
            "parity_2048": pl,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_cpu(sess, tok, 64, 8 if args.smoke else 25)
            entry["cpu_latency_512"] = _bench_cpu(sess, tok, 512, 4 if args.smoke else 12)
            entry["cpu_latency_1024"] = _bench_cpu(sess, tok, 1024, 3 if args.smoke else 8)
            entry["cpu_latency_2048"] = _bench_cpu(sess, tok, 2048, 3 if args.smoke else 6)
            print(f"[onnx_v2] PASS {tag}: {entry['size_mb']} MB | short={ps['agreement']}/{ps['max_abs_prob_diff']} | 2k={pl['agreement']}/{pl['max_abs_prob_diff']} | 64tok={entry['cpu_latency_64']['p50_ms']}ms", flush=True)
        else:
            entry["deleted_due_to_parity_gate"] = True
            path.unlink(missing_ok=True)
            print(f"[onnx_v2] WITHHOLD {tag}: short={ps} | 2k={pl}", flush=True)
        report["artifacts"][tag] = entry

    (model_dir / "onnx_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[onnx_v2] Wrote {model_dir / 'onnx_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
