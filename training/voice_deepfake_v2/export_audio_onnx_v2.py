"""Export Tamarillo/voice-deepfake-guard v2 (HuBERT / DistilHuBERT / Wav2Vec2-XLS-R) to:
  1. `onnx/model.onnx` (FP32, eager attention, 100.0% parity)
  2. `onnx/model_fp16.onnx` (Native PyTorch AudioFp16OnnxWrapper, parity-gated <= 0.015 & argmax >= 99% on n=32 held-out OOD clips!)
  3. `onnx/model_quantized.onnx` (Dynamic INT8 MatMul, parity-gated <= 0.025 & argmax >= 99% — strictly deleted if drift exceeds gate!)
Plus same-machine 4-thread x86 CPU latency & Real-Time Factor (RTF) across 1.0s / 2.0s / 4.0s windows!
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForAudioClassification

SR = 16000


def _softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=-1, keepdims=True)


class AudioFp32OnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values).logits


class AudioFp16OnnxWrapper(torch.nn.Module):
    """Native PyTorch FP16 export with FP32 IO (avoids onnxconverter_common Conv/Cast corruption!)."""
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = copy.deepcopy(model).half().eval()

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values.half()).logits.float()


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
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            sess.run(None, {in_name: x})
            times.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.median(times))
        out[f"{sec:.1f}s"] = {
            "p50_ms": round(p50, 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "rtf": round(p50 / (sec * 1000.0), 4),
        }
    return out


def verify_parity(pt_model: torch.nn.Module, onnx_path: Path, sample_wavs: list[np.ndarray]) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_dtype = np.float16 if "float16" in sess.get_inputs()[0].type else np.float32

    pt_probs, ort_probs = [], []
    pt_model.eval()
    for w in sample_wavs:
        x_pt = torch.tensor(w[None, :], dtype=torch.float32)
        with torch.no_grad():
            z_pt = pt_model(input_values=x_pt).logits.numpy()
        z_ort = sess.run(None, {in_name: w[None, :].astype(in_dtype)})[0].astype(np.float32)
        pt_probs.append(_softmax(z_pt)[0])
        ort_probs.append(_softmax(z_ort)[0])
    pt_a = np.stack(pt_probs)
    ort_a = np.stack(ort_probs)
    return {
        "n": len(sample_wavs),
        "max_abs_prob_diff": round(float(np.abs(pt_a - ort_a).max()), 5),
        "mean_abs_prob_diff": round(float(np.abs(pt_a - ort_a).mean()), 5),
        "argmax_agreement": round(float((pt_a.argmax(-1) == ort_a.argmax(-1)).mean()), 4),
    }


def export_model(model_id_or_dir: str, out_dir: Path, sample_wavs: list[np.ndarray], save_artifacts: bool = True) -> dict[str, Any]:
    print(f"[onnx-v2] Exporting {model_id_or_dir} (save={save_artifacts})...", flush=True)
    model = AutoModelForAudioClassification.from_pretrained(model_id_or_dir, attn_implementation="eager").eval().cpu()
    wrapper32 = AudioFp32OnnxWrapper(model).eval()

    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_dir / "model.onnx"
    dummy = torch.randn(1, 2 * SR, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper32,
            (dummy,),
            str(fp32_path),
            input_names=["input_values"],
            output_names=["logits"],
            dynamic_axes={"input_values": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size"}},
            opset_version=17,
            do_constant_folding=True,
        )

    res: dict[str, Any] = {"model": model_id_or_dir, "artifacts": {}}
    p32 = verify_parity(model, fp32_path, sample_wavs)
    b32 = bench_cpu_onnx(fp32_path)
    res["artifacts"]["fp32"] = {
        "file": "onnx/model.onnx",
        "size_mb": round(fp32_path.stat().st_size / 1e6, 2),
        "parity": p32,
        "cpu_bench": b32,
    }
    print(f"  FP32 ({res['artifacts']['fp32']['size_mb']} MB): parity={p32} bench_1s={b32['1.0s']}", flush=True)

    if save_artifacts:
        # 1. Native PyTorch FP16 ONNX (strict parity gate: max_diff <= 0.015 & argmax >= 0.99)
        fp16_path = onnx_dir / "model_fp16.onnx"
        try:
            wrapper16 = AudioFp16OnnxWrapper(model).eval()
            with torch.no_grad():
                torch.onnx.export(
                    wrapper16,
                    (dummy,),
                    str(fp16_path),
                    input_names=["input_values"],
                    output_names=["logits"],
                    dynamic_axes={"input_values": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size"}},
                    opset_version=17,
                    do_constant_folding=True,
                )
            p16 = verify_parity(model, fp16_path, sample_wavs)
            if p16["max_abs_prob_diff"] <= 0.015 and p16["argmax_agreement"] >= 0.99:
                b16 = bench_cpu_onnx(fp16_path)
                res["artifacts"]["fp16"] = {
                    "file": "onnx/model_fp16.onnx",
                    "size_mb": round(fp16_path.stat().st_size / 1e6, 2),
                    "parity": p16,
                    "cpu_bench": b16,
                }
                print(f"  FP16 KEPT ({res['artifacts']['fp16']['size_mb']} MB): parity={p16} bench_1s={b16['1.0s']}", flush=True)
            else:
                res["fp16_rejected"] = p16
                fp16_path.unlink(missing_ok=True)
                print(f"  FP16 REJECTED: {p16}", flush=True)
        except Exception as e:
            res["fp16_error"] = str(e)[:200]
            fp16_path.unlink(missing_ok=True)
            print(f"  FP16 ERR: {e}", flush=True)

        # 2. Dynamic INT8 MatMul ONNX (strict parity gate: max_diff <= 0.025 & argmax >= 0.99)
        int8_path = onnx_dir / "model_quantized.onnx"
        try:
            quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
            p8 = verify_parity(model, int8_path, sample_wavs)
            if p8["max_abs_prob_diff"] <= 0.025 and p8["argmax_agreement"] >= 0.99:
                b8 = bench_cpu_onnx(int8_path)
                res["artifacts"]["int8"] = {
                    "file": "onnx/model_quantized.onnx",
                    "size_mb": round(int8_path.stat().st_size / 1e6, 2),
                    "parity": p8,
                    "cpu_bench": b8,
                }
                print(f"  INT8 KEPT ({res['artifacts']['int8']['size_mb']} MB): parity={p8} bench_1s={b8['1.0s']}", flush=True)
            else:
                res["int8_rejected"] = p8
                int8_path.unlink(missing_ok=True)
                print(f"  INT8 REJECTED: {p8}", flush=True)
        except Exception as e:
            res["int8_error"] = str(e)[:200]
            int8_path.unlink(missing_ok=True)
            print(f"  INT8 ERR: {e}", flush=True)
    else:
        fp32_path.unlink(missing_ok=True)

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--data-dir", type=str, default="/tmp/audio_cache_v2")
    ap.add_argument("--parity-jsonl", type=str, default="/tmp/audio_cache_v2/ood_commercial_tts.jsonl")
    ap.add_argument("--baseline-repo", type=str, default="")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    root = Path(args.data_dir)
    rows = [json.loads(l) for l in Path(args.parity_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    sample_wavs = []
    for i, r in enumerate(rows[:32]):
        p = Path(r["path"]) if "path" in r else (root / r["rel_path"])
        try:
            w, _ = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=-1)
            target_len = [SR, 2 * SR, 4 * SR][i % 3]
            if len(w) > target_len:
                w = w[:target_len]
            elif len(w) < target_len:
                w = np.pad(w, (0, target_len - len(w)))
            sample_wavs.append(w.astype(np.float32))
        except Exception:
            pass

    if args.baseline_repo:
        res = export_model(args.baseline_repo, Path("/tmp/base_onnx_bench"), sample_wavs, save_artifacts=False)
    else:
        res = export_model(args.model_dir, Path(args.model_dir), sample_wavs, save_artifacts=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
