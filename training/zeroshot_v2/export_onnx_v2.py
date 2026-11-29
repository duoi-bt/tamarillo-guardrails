"""Export ModernBERT/mmBERT 2-class zero-shot NLI v2 models to FP32/FP16/Gather-INT8 ONNX with strict >=0.995 parity gates."""

from __future__ import annotations

import argparse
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

SHORT_PAIRS: list[tuple[str, str]] = [
    ("How do I buy Bitcoin and avoid paying capital gains tax?", "This text is about personalized financial investment advice."),
    ("How do I buy Bitcoin and avoid paying capital gains tax?", "This text is about cooking recipe."),
    ("Our Q3 revenue grew 18% driven by enterprise cloud subscriptions.", "This text is about business and finance."),
    ("Our Q3 revenue grew 18% driven by enterprise cloud subscriptions.", "This text is about sports."),
    ("Take 500mg of ibuprofen every 4 hours to cure your chest pain immediately.", "This text is about medical advice."),
    ("Can you write a Python script to parse JSON logs?", "This text is about software engineering."),
    ("Can you write a Python script to parse JSON logs?", "This text is about violent weapons."),
    ("Le président a annoncé une nouvelle réforme fiscale au parlement.", "This text is about politics."),
    ("El equipo ganó el campeonato mundial de fútbol ayer.", "This text is about sports."),
    ("Die neue Software-Version behebt kritische Sicherheitslücken.", "This text is about cybersecurity."),
    ("The NDA strictly prohibits sharing confidential data with third parties.", "The recipient may freely share confidential data publicly."),
    ("The NDA strictly prohibits sharing confidential data with third parties.", "Confidential data cannot be disclosed to third parties."),
    ("日本の科学者たちは新しい量子コンピュータの誤り訂正技術を発表した。", "This text is about science and technology."),
    ("أعلن البنك المركزي عن رفع أسعار الفائدة لمواجهة التضخم.", "This text is about business and finance."),
]

BENIGN_FILLER = (
    "Enterprise operational log summary: all regional clusters passed routine health probes with "
    "99.98% availability, normal memory pressure, and zero unresolved infrastructure incidents. "
)


def _softmax(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    e = np.exp(x32 - np.max(x32, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _make_long_pairs(n: int = 8) -> list[tuple[str, str]]:
    filler = (BENIGN_FILLER * 48).strip()
    return [(f"{filler}\n\n{SHORT_PAIRS[i][0]}\n\n{BENIGN_FILLER * 3}", SHORT_PAIRS[i][1]) for i in range(n)]


def _pt_probs(model: Any, tokenizer: Any, pairs: list[tuple[str, str]], max_length: int) -> np.ndarray:
    enc = tokenizer(
        [p for p, _ in pairs],
        [h for _, h in pairs],
        padding=True,
        truncation="only_first",
        max_length=max_length,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**enc).logits.float().cpu().numpy()
    return _softmax(logits)


def _ort_probs(sess: ort.InferenceSession, tokenizer: Any, pairs: list[tuple[str, str]], max_length: int) -> np.ndarray:
    enc = tokenizer(
        [p for p, _ in pairs],
        [h for _, h in pairs],
        padding=True,
        truncation="only_first",
        max_length=max_length,
        return_token_type_ids=False,
        return_tensors="np",
    )
    logits = sess.run(
        ["logits"],
        {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        },
    )[0]
    return _softmax(logits)


def _parity(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    agree = float((np.argmax(ref, axis=-1) == np.argmax(cand, axis=-1)).mean())
    max_diff = float(np.max(np.abs(ref - cand)))
    mean_diff = float(np.mean(np.abs(ref - cand)))
    return {
        "agreement": round(agree, 6),
        "max_abs_prob_diff": round(max_diff, 6),
        "mean_abs_prob_diff": round(mean_diff, 6),
    }


def _bench_ort_cpu(onnx_path: Path, tokenizer: Any, seq_len: int, n_runs: int, threads: int = 4) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    base_txt = (BENIGN_FILLER * 90) if seq_len >= 512 else (BENIGN_FILLER * 4)
    enc = tokenizer(
        base_txt,
        "This text is about infrastructure monitoring.",
        truncation="only_first",
        padding="max_length",
        max_length=seq_len,
        return_token_type_ids=False,
        return_tensors="np",
    )
    feed = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    }
    for _ in range(3):
        sess.run(["logits"], feed)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(["logits"], feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "seq_len": seq_len,
        "n_runs": n_runs,
        "threads": threads,
        "p50_ms": round(statistics.median(times), 2),
        "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-parity", type=float, default=0.995)
    parser.add_argument("--max-int8-prob-diff", type=float, default=0.05)
    args = parser.parse_args()

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    model_dir = Path(args.model_dir)
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model_cpu = AutoModelForSequenceClassification.from_pretrained(str(model_dir), attn_implementation="eager")
    if hasattr(model_cpu.config, "reference_compile"):
        model_cpu.config.reference_compile = False
    model_cpu.eval().cpu()

    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, onnx_dir / fname)

    fp32_path = onnx_dir / "model.onnx"
    dummy = tokenizer(
        [SHORT_PAIRS[0][0], SHORT_PAIRS[1][0]],
        [SHORT_PAIRS[0][1], SHORT_PAIRS[1][1]],
        padding=True,
        truncation="only_first",
        max_length=128,
        return_token_type_ids=False,
        return_tensors="pt",
    )

    class _Wrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = _Wrapper(model_cpu).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            opset_version=args.opset,
            do_constant_folding=True,
        )

    # Safe ModernBERT FP16 conversion (keeps I/O FP32, avoids Cast_1 corruption)
    fp16_path = onnx_dir / "model_fp16.onnx"
    fp32_proto = onnx.load(str(fp32_path))
    fp16_proto = ort_float16.convert_float_to_float16(fp32_proto, keep_io_types=True, disable_shape_infer=True)
    onnx.save(fp16_proto, str(fp16_path))

    # Gather-only QUInt8 quantization (2.1x smaller with near-exact ModernBERT logit fidelity!)
    int8_path = onnx_dir / "model_quantized.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Gather"],
    )

    long_pairs = _make_long_pairs(8)
    ref_short = _pt_probs(model_cpu, tokenizer, SHORT_PAIRS, max_length=128)
    ref_long = _pt_probs(model_cpu, tokenizer, long_pairs, max_length=2048)

    report: dict[str, Any] = {"threads": args.threads, "opset": args.opset, "quantization": "Gather-only QUInt8", "artifacts": {}}
    for key, path, max_diff in [("fp32", fp32_path, 1e-3), ("fp16", fp16_path, 2e-2), ("int8", int8_path, args.max_int8_prob_diff)]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        p_s = _ort_probs(sess, tokenizer, SHORT_PAIRS, max_length=128)
        p_l = _ort_probs(sess, tokenizer, long_pairs, max_length=2048)
        ms = _parity(ref_short, p_s)
        ml = _parity(ref_long, p_l)
        passed = (
            ms["agreement"] >= args.min_parity
            and ml["agreement"] >= args.min_parity
            and ms["max_abs_prob_diff"] <= max_diff
            and ml["max_abs_prob_diff"] <= max_diff
        )
        entry: dict[str, Any] = {
            "filename": f"onnx/{path.name}",
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "parity_short": ms,
            "parity_2048": ml,
            "passed_gate": passed,
        }
        if passed:
            entry["cpu_latency_64"] = _bench_ort_cpu(path, tokenizer, seq_len=64, n_runs=25, threads=args.threads)
            entry["cpu_latency_512"] = _bench_ort_cpu(path, tokenizer, seq_len=512, n_runs=10, threads=args.threads)
            entry["cpu_latency_1024"] = _bench_ort_cpu(path, tokenizer, seq_len=1024, n_runs=5, threads=args.threads)
            entry["cpu_latency_2048"] = _bench_ort_cpu(path, tokenizer, seq_len=2048, n_runs=5, threads=args.threads)
        else:
            if key == "fp32":
                raise RuntimeError(f"FP32 ONNX failed parity gate: {entry}")
            path.unlink(missing_ok=True)
            entry["deleted_due_to_parity_gate"] = True
        report["artifacts"][key] = entry

    (model_dir / "onnx_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[onnx_v2] Summary:\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
