#!/usr/bin/env python3
"""Export Tamarillo/voice-deepfake-guard v4 to FP32, Native FP16, and Parity-Gated INT8 ONNX.

Fixes all Xenoah/Muse Paper #065 ONNX parity & degenerate-input audit findings:
  1. Uses exact production `Wav2Vec2FeatureExtractor` zero-mean/unit-variance normalization (matching quickstart & SDK).
  2. Verifies every shipped ONNX artifact across the FULL 800-clip held-out `ood_kokoro_2026` suite (not n=32 unnormalized clips!)
     with exact sample-level `max_abs_prob_diff`, `mean_abs_prob_diff`, `argmax_agreement`, and OOD EER/AUC parity!
  3. Automatically withholds/deletes any quantized export whose full-OOD `max_abs_prob_diff > 0.05` or `argmax_agreement < 0.99`.
  4. Runs empirical degenerate-input audio probes (3s silence, 440Hz sine, impulse clicks, white noise) and saves exact scores.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

SR = 16000


def _softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


def compute_eer(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


class AudioFp32OnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values).logits


class AudioFp16OnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = copy.deepcopy(model).half().eval()

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values.half()).logits.float()


def load_normalized_ood_suite(data_dir: Path, fe: Wav2Vec2FeatureExtractor, jsonl_name: str, max_sec: float = 4.0) -> tuple[list[np.ndarray], np.ndarray]:
    rows = [json.loads(l) for l in (data_dir / jsonl_name).read_text(encoding="utf-8").splitlines() if l.strip()]
    wavs, labels = [], []
    max_n = int(max_sec * SR)
    for r in rows:
        fp = data_dir / r["rel_path"]
        w, sr = sf.read(str(fp), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=-1)
        if len(w) > max_n:
            w = w[:max_n]
        elif len(w) < SR:
            w = np.pad(w, (0, SR - len(w)))
        norm = fe(w, sampling_rate=SR, return_tensors="np")["input_values"][0].astype(np.float32)
        wavs.append(norm)
        labels.append(int(r["label"]))  # 0=fake, 1=real
    assert len(wavs) >= 100, f"OOD parity suite {jsonl_name} has only {len(wavs)} clips (<100)!"
    return wavs, np.array(labels, dtype=np.int32)


@torch.no_grad()
def score_pt(model: torch.nn.Module, wavs: list[np.ndarray], device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for w in wavs:
        x = torch.tensor(w[None, :], dtype=torch.float32, device=device)
        z = model(input_values=x).logits.float().cpu().numpy()
        probs.append(_softmax(z)[0])
    return np.stack(probs)


def verify_full_ood_parity(pt_probs: np.ndarray, labels: np.ndarray, onnx_path: Path, wavs: list[np.ndarray]) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_dtype = np.float16 if "float16" in sess.get_inputs()[0].type else np.float32
    ort_probs = []
    for w in wavs:
        z = sess.run(None, {in_name: w[None, :].astype(in_dtype)})[0].astype(np.float32)
        ort_probs.append(_softmax(z)[0])
    ort_a = np.stack(ort_probs)
    diff = np.abs(pt_probs - ort_a)
    y_fake = (labels == 0).astype(np.int32)
    return {
        "n_clips": len(wavs),
        "normalized": True,
        "max_abs_prob_diff": round(float(diff.max()), 5),
        "mean_abs_prob_diff": round(float(diff.mean()), 5),
        "argmax_agreement": round(float((pt_probs.argmax(-1) == ort_a.argmax(-1)).mean()), 5),
        "ood_eer": round(compute_eer(y_fake, ort_a[:, 0]), 5),
        "ood_roc_auc": round(float(roc_auc_score(y_fake, ort_a[:, 0])), 5),
    }


def probe_degenerate_audio(onnx_path: Path, fe: Wav2Vec2FeatureExtractor) -> dict[str, Any]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    n = 3 * SR
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(42)
    clicks = np.zeros(n, dtype=np.float32)
    clicks[::1600] = 0.9
    probes = {
        "silence_zeros": np.zeros(n, dtype=np.float32),
        "sine_440hz": (0.5 * np.sin(2 * math.pi * 440.0 * t)).astype(np.float32),
        "impulse_clicks": clicks,
        "white_noise": (0.1 * rng.standard_normal(n)).astype(np.float32),
    }
    out = {}
    for k, wav in probes.items():
        arr = fe(wav, sampling_rate=SR, return_tensors="np")["input_values"].astype(np.float32)
        p = _softmax(sess.run(None, {in_name: arr})[0])[0]
        out[k] = {"p_fake": round(float(p[0]), 4), "p_real": round(float(p[1]), 4), "pred": "fake" if p[0] >= 0.5 else "real"}
    return out


def bench_cpu_onnx(onnx_path: Path, dur_secs: tuple[float, ...] = (1.0, 2.0, 4.0), threads: int = 4) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_dtype = np.float16 if "float16" in sess.get_inputs()[0].type else np.float32
    out = {}
    rng = np.random.default_rng(7)
    for sec in dur_secs:
        x = rng.standard_normal((1, int(sec * SR))).astype(in_dtype)
        for _ in range(3):
            sess.run(None, {in_name: x})
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            sess.run(None, {in_name: x})
            ts.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.median(ts))
        out[f"{sec:.1f}s"] = {"p50_ms": round(p50, 2), "p95_ms": round(float(np.percentile(ts, 95)), 2), "rtf": round(p50 / (sec * 1000.0), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--ood-jsonl", type=str, default="ood_kokoro_balanced800.jsonl")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    mdir, ddir = Path(args.model_dir), Path(args.data_dir)
    onnx_dir = mdir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    fe = Wav2Vec2FeatureExtractor.from_pretrained(str(mdir))
    pt_model = AutoModelForAudioClassification.from_pretrained(str(mdir), attn_implementation="eager").eval().cpu()
    wavs, labels = load_normalized_ood_suite(ddir, fe, args.ood_jsonl)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_probs = score_pt(pt_model.to(device), wavs, device)
    pt_model.cpu()

    dummy = torch.randn(1, 2 * SR, dtype=torch.float32)
    fp32_p = onnx_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            AudioFp32OnnxWrapper(pt_model).eval(),
            (dummy,),
            str(fp32_p),
            input_names=["input_values"],
            output_names=["logits"],
            dynamic_axes={"input_values": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size"}},
            opset_version=17,
            do_constant_folding=True,
        )
    p32 = verify_full_ood_parity(pt_probs, labels, fp32_p, wavs)
    b32 = bench_cpu_onnx(fp32_p)
    deg = probe_degenerate_audio(fp32_p, fe)

    report: dict[str, Any] = {
        "parity_suite": args.ood_jsonl,
        "degenerate_probes": deg,
        "artifacts": {
            "fp32": {"file": "onnx/model.onnx", "size_mb": round(fp32_p.stat().st_size / 1e6, 2), "parity": p32, "cpu_bench": b32}
        },
    }
    print(f"[ONNX FP32] {p32}", flush=True)

    # Native FP16
    fp16_p = onnx_dir / "model_fp16.onnx"
    try:
        with torch.no_grad():
            torch.onnx.export(
                AudioFp16OnnxWrapper(pt_model).eval(),
                (dummy,),
                str(fp16_p),
                input_names=["input_values"],
                output_names=["logits"],
                dynamic_axes={"input_values": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size"}},
                opset_version=17,
                do_constant_folding=True,
            )
        p16 = verify_full_ood_parity(pt_probs, labels, fp16_p, wavs)
        if p16["max_abs_prob_diff"] <= 0.02 and p16["argmax_agreement"] >= 0.99:
            report["artifacts"]["fp16"] = {"file": "onnx/model_fp16.onnx", "size_mb": round(fp16_p.stat().st_size / 1e6, 2), "parity": p16, "cpu_bench": bench_cpu_onnx(fp16_p)}
            print(f"[ONNX FP16 KEPT] {p16}", flush=True)
        else:
            fp16_p.unlink(missing_ok=True)
            report["fp16_withheld"] = p16
            print(f"[ONNX FP16 WITHHELD] {p16}", flush=True)
    except Exception as e:
        fp16_p.unlink(missing_ok=True)
        report["fp16_error"] = str(e)

    # Dynamic INT8 — strictly parity-gated on ALL 800 normalized OOD clips!
    q8_p = onnx_dir / "model_quantized.onnx"
    try:
        quantize_dynamic(str(fp32_p), str(q8_p), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"])
        p8 = verify_full_ood_parity(pt_probs, labels, q8_p, wavs)
        if p8["max_abs_prob_diff"] <= 0.05 and p8["argmax_agreement"] >= 0.99:
            report["artifacts"]["int8"] = {"file": "onnx/model_quantized.onnx", "size_mb": round(q8_p.stat().st_size / 1e6, 2), "parity": p8, "cpu_bench": bench_cpu_onnx(q8_p)}
            print(f"[ONNX INT8 KEPT] {p8}", flush=True)
        else:
            q8_p.unlink(missing_ok=True)
            report["int8_withheld"] = p8
            print(f"[ONNX INT8 WITHHELD] {p8}", flush=True)
    except Exception as e:
        q8_p.unlink(missing_ok=True)
        report["int8_error"] = str(e)

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
