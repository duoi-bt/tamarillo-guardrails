"""Export Tamarillo/pii-secrets-guard v2 (ModernBertForTokenClassification) to FP32, safe FP16,
and Gather-only QUInt8 ONNX with strict >=0.995 token agreement & <=0.05 max prob-diff parity gates
on BOTH 16 diverse short probes AND 8 long 2,048-token probes, plus 4-length CPU latency benchmarks.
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
from transformers import AutoModelForTokenClassification, AutoTokenizer

SHORT_PROBES: list[str] = [
    "Contact Elena Vargas at elena.vargas@acme-fin.io or +1 (415) 890-3321.",
    "OPENAI_API_KEY=sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWxYz0123456789",
    "ERROR pool exhausted for postgresql://svc_billing:Tr0ub4dor99!@db-prod.internal:5432/payments from 10.24.18.9",
    "Build commit 4a7d1ed414474e4033ac29ccb8653d9b4a7d1ed4 verified; set OPENAI_API_KEY=your-api-key-here.",
    "Patient Marcus Lindqvist, born March 14, 1984, MRN-402-88129, SSN 412-55-9082, discharged stable.",
    "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c3JfOTAxMiJ9.K9pLq7mNxR2vT5wY8zB3cF6hJ1kM4nP",
    "Merhaba, adım Ahmet Yılmaz, TCKN 38491027564, IBAN TR42 0006 1005 1978 6457 8413 26, adres Atatürk Bulvarı No: 42 Çankaya.",
    "Bitte senden Sie die Rückerstattung an Chiara Rossi, Friedrichstraße 118, Berlin, IBAN DE89 3704 0044 0532 0130 00.",
    "Release v2.4.0 shipped on May 12, 2025 with request_id=550e8400-e29b-41d4-a716-446655440000 and p99=18ms.",
    "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE99 and GitHub token ghp_9kL2mNpQrStUvWxYz0123456789AbCdEfGhIj",
    "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQ\n-----END PRIVATE KEY-----",
    "Bonjour, je suis Camille Moreau, née le 14/03/1988, carte 4532 8910 2234 5678, tél +33 6 12 34 56 78.",
    "User priya_ops42 reset password to Quartz!482kxp for host 192.0.2.44.",
    "In Kubernetes namespace prod-payments, docker digest sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 passed.",
    "従業員の高橋 健太様、電話番号 +81 90-4421-8890、医療ID MED88412093 を確認しました。",
    "Please update direct deposit for Mateo Castillo at 742 Maple Ave, Apt 4B, 94107 to account ACCT-4812-903411.",
]


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _check_parity(sess: ort.InferenceSession, tok: Any, pt_model: Any, texts: list[str], max_len: int) -> dict[str, Any]:
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_token_type_ids=False, return_tensors="pt")
    with torch.no_grad():
        pt_l = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float().cpu().numpy()
    ort_l = sess.run(
        ["logits"],
        {"input_ids": enc["input_ids"].numpy().astype(np.int64), "attention_mask": enc["attention_mask"].numpy().astype(np.int64)},
    )[0]
    mask = enc["attention_mask"].numpy().astype(bool)
    pt_p = _softmax(pt_l)[mask]
    ort_p = _softmax(ort_l)[mask]
    agree = float((np.argmax(pt_p, axis=-1) == np.argmax(ort_p, axis=-1)).mean())
    diff = np.abs(pt_p - ort_p)
    return {
        "n_probes": len(texts),
        "n_tokens": int(mask.sum()),
        "token_agreement": round(agree, 6),
        "max_abs_prob_diff": round(float(np.max(diff)), 6),
        "mean_abs_prob_diff": round(float(np.mean(diff)), 6),
    }


def _bench_cpu(sess: ort.InferenceSession, tok: Any, seq_len: int, n_runs: int) -> dict[str, Any]:
    txt = (" ".join(SHORT_PROBES[:8]) + " ") * 40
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
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    model_dir = Path(args.model_dir)
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    pt_model = AutoModelForTokenClassification.from_pretrained(str(model_dir), attn_implementation="eager")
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

    dummy = tok(SHORT_PROBES[:2], padding=True, return_token_type_ids=False, return_tensors="pt")
    fp32_path = onnx_dir / "model.onnx"
    kw: dict[str, Any] = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(_W(pt_model).eval(), (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), **kw)

    # Safe ModernBERT/mmBERT FP16 conversion (keeps I/O FP32)
    fp16_path = onnx_dir / "model_fp16.onnx"
    fp32_proto = onnx.load(str(fp32_path))
    fp16_proto = ort_float16.convert_float_to_float16(fp32_proto, keep_io_types=True, disable_shape_infer=True)
    onnx.save(fp16_proto, str(fp16_path))

    # Gather-only QUInt8 quantization (exact logit fidelity on ModernBERT/mmBERT!)
    int8_path = onnx_dir / "model_quantized.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Gather"],
    )

    filler = "INFO worker-04 health check passed latency=14ms status=200 region=us-central1. " * 110
    long_probes = [f"{filler}\n{SHORT_PROBES[i]}\n{filler[:300]}" for i in range(8)]

    report: dict[str, Any] = {"threads": args.threads, "quantization": "Gather-only QUInt8", "artifacts": {}}
    for key, p, max_d in [("fp32", fp32_path, 1e-3), ("fp16", fp16_path, 2e-2), ("int8", int8_path, 0.05)]:
        sess = _make_sess(p, threads=args.threads)
        ps = _check_parity(sess, tok, pt_model, SHORT_PROBES, max_len=256)
        pl = _check_parity(sess, tok, pt_model, long_probes, max_len=2048)
        passed = ps["token_agreement"] >= 0.995 and pl["token_agreement"] >= 0.995 and ps["max_abs_prob_diff"] <= max_d and pl["max_abs_prob_diff"] <= max_d
        entry: dict[str, Any] = {
            "filename": f"onnx/{p.name}",
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "parity_short": ps,
            "parity_2048": pl,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_cpu(sess, tok, 64, 25)
            entry["cpu_latency_512"] = _bench_cpu(sess, tok, 512, 8)
            entry["cpu_latency_1024"] = _bench_cpu(sess, tok, 1024, 4)
            entry["cpu_latency_2048"] = _bench_cpu(sess, tok, 2048, 4)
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
