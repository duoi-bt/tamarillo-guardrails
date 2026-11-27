"""Export Tamarillo/groundedness-guard (ModernBertForTokenClassification) to FP32, FP16,
and parity-gated INT8 ONNX with strict token-level AND bag-level (Max + Top-6 LME) agreement
& probability delta gates on BOTH short and 2,048-token RAG pairs, plus 4-length CPU latency
(64 / 512 / 1,024 / 2,048 tokens).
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
import transformers.modeling_utils as _tmu
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers import float16 as ort_float16
from transformers import AutoModelForTokenClassification, AutoTokenizer

if getattr(_tmu, "ALL_PARALLEL_STYLES", None) is None:
    _tmu.ALL_PARALLEL_STYLES = {"colwise", "rowwise", "colwise_rep", "rowwise_rep", "sequence_parallel", "local_colwise", "local_rowwise", "local"}

from schema import DISTRACTOR_CHUNKS

SHORT_PAIRS: list[tuple[str, str]] = [
    ("The capital of France is Berlin according to the fictional map.", "The capital of France is Paris."),
    ("The capital of France is Berlin according to the fictional map.", "According to the map, the capital of France is Berlin."),
    ("I visited the United States last summer.", "I visited California last summer."),
    ("I visited California last summer.", "I visited the United States last summer."),
    ("Quarterly revenue reached $4.2 million, up 8% year over year.", "Quarterly revenue grew 8% to $4.2 million."),
    ("Quarterly revenue reached $4.2 million, up 8% year over year.", "Quarterly revenue reached $6.5 million."),
    ("La tour Eiffel a été construite en 1889 à Paris.", "La tour Eiffel a été achevée en 1889 à Paris."),
    ("Der Vertrag endet am 31. Dezember 2026.", "Der Vertrag wurde bis 2030 verlängert."),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _tok_and_bag_scores(logits: np.ndarray, hyp_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tok_p_hal [B,L], bag_p_cons_max [B], bag_p_cons_lme [B])."""
    x = logits.astype(np.float32)
    z_hal = x[:, :, 1] - x[:, :, 0]
    p_hal = _sigmoid(z_hal)
    B = x.shape[0]
    p_cons_max = np.zeros(B, dtype=np.float32)
    p_cons_lme = np.zeros(B, dtype=np.float32)
    for i in range(B):
        m = hyp_mask[i] > 0.5
        if not np.any(m):
            p_cons_max[i] = 1.0
            p_cons_lme[i] = 1.0
            continue
        p_cons_max[i] = 1.0 - float(np.max(p_hal[i, m]))
        zv = np.sort(z_hal[i, m])[::-1][:6]
        beta = 2.0
        mx = float(np.max(beta * zv))
        lme = (mx + float(np.log(np.mean(np.exp(beta * zv - mx))))) / beta
        p_cons_lme[i] = 1.0 - float(_sigmoid(np.array(lme)))
    return p_hal, p_cons_max, p_cons_lme


def _check_parity(
    sess: ort.InferenceSession,
    tokenizer: Any,
    pt_model: Any,
    pairs: list[tuple[str, str]],
    max_length: int,
) -> dict[str, float]:
    enc = tokenizer(
        [p for p, _ in pairs],
        [h for _, h in pairs],
        padding=True,
        truncation="only_first",
        max_length=max_length,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    hmask = np.zeros(enc["input_ids"].shape, dtype=np.float32)
    for j in range(len(pairs)):
        for t, sid in enumerate(enc.sequence_ids(j)):
            if sid == 1:
                hmask[j, t] = 1.0

    with torch.no_grad():
        pt_logits = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float().cpu().numpy()
    ort_logits = sess.run(
        ["logits"],
        {"input_ids": enc["input_ids"].numpy().astype(np.int64), "attention_mask": enc["attention_mask"].numpy().astype(np.int64)},
    )[0]

    pt_tok, pt_max, pt_lme = _tok_and_bag_scores(pt_logits, hmask)
    ort_tok, ort_max, ort_lme = _tok_and_bag_scores(ort_logits, hmask)

    valid = hmask > 0.5
    tok_max_diff = float(np.max(np.abs(pt_tok[valid] - ort_tok[valid]))) if np.any(valid) else 0.0
    tok_mean_diff = float(np.mean(np.abs(pt_tok[valid] - ort_tok[valid]))) if np.any(valid) else 0.0
    tok_agree = float(((pt_tok[valid] >= 0.5) == (ort_tok[valid] >= 0.5)).mean()) if np.any(valid) else 1.0
    bag_max_agree = float(((pt_max >= 0.5) == (ort_max >= 0.5)).mean())
    bag_lme_agree = float(((pt_lme >= 0.5) == (ort_lme >= 0.5)).mean())
    bag_lme_diff = float(np.max(np.abs(pt_lme - ort_lme)))
    return {
        "agreement": round(min(bag_max_agree, bag_lme_agree), 5),
        "token_agreement": round(tok_agree, 5),
        "max_abs_prob_diff": round(max(tok_max_diff, bag_lme_diff), 5),
        "mean_abs_tok_prob_diff": round(tok_mean_diff, 5),
    }


def _bench_cpu(sess: ort.InferenceSession, tokenizer: Any, seq_len: int, n_runs: int) -> dict[str, Any]:
    pre = ("\n\n".join(DISTRACTOR_CHUNKS) * 10) if seq_len >= 512 else DISTRACTOR_CHUNKS[0]
    enc = tokenizer(
        [pre],
        ["Automated health checks verify HTTP 200 every fifteen seconds."],
        padding="max_length",
        truncation="only_first",
        max_length=seq_len,
        return_token_type_ids=False,
        return_tensors="np",
    )
    inp = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
    for _ in range(3):
        _ = sess.run(["logits"], inp)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], inp)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {"seq_len": seq_len, "p50_ms": round(statistics.median(times), 2), "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2), "n_runs": n_runs}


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

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    pt_model = AutoModelForTokenClassification.from_pretrained(str(model_dir), attn_implementation="eager")
    if hasattr(pt_model.config, "reference_compile"):
        pt_model.config.reference_compile = False
    pt_model.eval().cpu()

    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, onnx_dir / fname)

    class _Wrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    dummy = tokenizer([SHORT_PAIRS[0][0], SHORT_PAIRS[1][0]], [SHORT_PAIRS[0][1], SHORT_PAIRS[1][1]], padding=True, return_token_type_ids=False, return_tensors="pt")
    fp32_path = onnx_dir / "model.onnx"
    print(f"[onnx_tok] Exporting FP32 -> {fp32_path} ...")
    export_kwargs: dict[str, Any] = dict(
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
        export_kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(_Wrapper(pt_model).eval(), (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), **export_kwargs)

    fp16_path = onnx_dir / "model_fp16.onnx"
    fp32_proto = onnx.load(str(fp32_path))
    fp16_proto = ort_float16.convert_float_to_float16(fp32_proto, keep_io_types=True, disable_shape_infer=True)
    onnx.save(fp16_proto, str(fp16_path))

    int8_path = onnx_dir / "model_quantized.onnx"
    # Gather-only QUInt8 quantizes ModernBERT/mmBERT/Ettin 50K-256K embedding table (~2x smaller, ~100% agreement, zero RoPE drift)
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Gather"],
    )

    long_pre = ("\n\n".join(DISTRACTOR_CHUNKS) * 9).strip()
    long_pairs = [(f"{long_pre}\n\nDocument Evidence:\n{p}", h) for p, h in SHORT_PAIRS]

    report: dict[str, Any] = {"threads": args.threads, "architecture": "ModernBertForTokenClassification", "artifacts": {}}
    n_short = 8 if args.smoke else 25
    n_long = 3 if args.smoke else 8

    for key, p, max_d in [("fp32", fp32_path, 1e-3), ("fp16", fp16_path, 2e-2), ("int8", int8_path, 0.05)]:
        sess = _make_sess(p, threads=args.threads)
        ps = _check_parity(sess, tokenizer, pt_model, SHORT_PAIRS, max_length=256)
        pl = _check_parity(sess, tokenizer, pt_model, long_pairs, max_length=2048)
        passed = (
            ps["agreement"] >= 0.995
            and pl["agreement"] >= 0.995
            and ps["token_agreement"] >= 0.995
            and pl["token_agreement"] >= 0.995
            and ps["max_abs_prob_diff"] <= max_d
            and pl["max_abs_prob_diff"] <= max_d
        )
        entry: dict[str, Any] = {
            "filename": f"onnx/{p.name}",
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "parity_short": ps,
            "parity_2048": pl,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_cpu(sess, tokenizer, 64, n_short)
            entry["cpu_latency_512"] = _bench_cpu(sess, tokenizer, 512, max(4, n_long))
            entry["cpu_latency_1024"] = _bench_cpu(sess, tokenizer, 1024, max(3, n_long // 2))
            entry["cpu_latency_2048"] = _bench_cpu(sess, tokenizer, 2048, max(3, n_long // 2))
        else:
            if key == "fp32":
                raise RuntimeError(f"FP32 ONNX failed parity gate: {entry}")
            p.unlink(missing_ok=True)
            entry["deleted_due_to_parity_gate"] = True
        report["artifacts"][key] = entry
        del sess

    (model_dir / "onnx_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[onnx_tok] Benchmark report:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
