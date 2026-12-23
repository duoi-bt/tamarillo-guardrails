"""Apache-2.0 Multimodal AI Forensics Adapters (Text, Image & Voice Deepfake — PyTorch & ONNX).

Covers:
  - `AITextForensicsGuard` (`Tamarillo/ai-text-forensics-guard-{tiny-en,small-en,base-en}` v3/v2
    + 10-language `Tamarillo/ai-text-forensics-guard-small`)
  - `AIImageForensicsGuard` (`Tamarillo/ai-image-forensics-guard-{tiny,small,base}` v3)
  - `VoiceDeepfakeGuard` (`Tamarillo/voice-deepfake-guard-{tiny-en,small-en,base}` v3)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ForensicsResult:
    label: str  # "ai_generated" / "spoof" | "human" / "bonafide"
    is_synthetic: bool
    synthetic_prob: float
    authentic_prob: float
    temperature: float = 1.0


def decode_binary_forensics(
    logits: np.ndarray,
    pos_label: str = "ai_generated",
    neg_label: str = "human",
    temperature: float = 1.0,
    threshold: float = 0.50,
    pos_idx: int = 1,
) -> ForensicsResult:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected 2 logits, got shape {logits.shape}")
    temp = max(float(temperature), 1e-4)
    scaled = arr[:2] / temp
    shifted = scaled - float(np.max(scaled))
    ex = np.exp(shifted)
    probs = ex / float(np.sum(ex))
    p_pos = float(probs[pos_idx])
    p_neg = float(probs[1 - pos_idx])
    is_syn = p_pos >= threshold
    return ForensicsResult(
        label=pos_label if is_syn else neg_label,
        is_synthetic=is_syn,
        synthetic_prob=round(p_pos, 4),
        authentic_prob=round(p_neg, 4),
        temperature=round(temp, 4),
    )


def preprocess_image_rgb(image: Any, size: int = 224) -> np.ndarray:
    """Resize/normalize PIL Image or file path to NCHW float32 tensor (ImageNet mean/std)."""
    from PIL import Image

    img = Image.open(image).convert("RGB") if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__") else image.convert("RGB")
    img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def normalize_waveform_16k(waveform: np.ndarray, max_samples: int = 64000) -> np.ndarray:
    """Zero-mean unit-variance normalize a 16 kHz mono waveform (<=4.0s default) to [1, T] float32."""
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("Empty audio waveform")
    if x.size > max_samples:
        x = x[:max_samples]
    x = (x - float(np.mean(x))) / (float(np.std(x)) + 1e-7)
    return x[None, :].astype(np.float32)


def default_text_forensics_onnx_filename(model_id: str) -> str:
    """Choose the recommended CPU ONNX file for a Tamarillo AI-text forensics checkpoint."""
    low = model_id.lower()
    if low.endswith("-small") or low.endswith("-base") or low.endswith("-base-en"):
        return "onnx/model_quantized.onnx"
    return "onnx/model_fp16.onnx"


class AITextForensicsGuard:
    """Zero-PyTorch ONNX or PyTorch AI-generated text detector (`Tamarillo/ai-text-forensics-guard-*`).

    Supports English (`tiny-en`, `small-en`, `base-en`) and 10-language multilingual (`small`,
    covering `en, de, es, fr, pt, ru, ar, hi, ja, zh` plus strong zero-shot transfer).
    """

    MODELS: dict[str, str] = {
        "tiny-en": "Tamarillo/ai-text-forensics-guard-tiny-en",
        "small": "Tamarillo/ai-text-forensics-guard-small",
        "multilingual": "Tamarillo/ai-text-forensics-guard-small",
        "small-en": "Tamarillo/ai-text-forensics-guard-small-en",
        "base-en": "Tamarillo/ai-text-forensics-guard-base-en",
    }

    @classmethod
    def from_tier(
        cls,
        tier: str = "tiny-en",
        backend: str = "onnx",
        onnx_filename: str | None = None,
        max_length: int = 2048,
        threads: int = 4,
    ) -> AITextForensicsGuard:
        """Instantiate from a shorthand tier (`tiny-en`, `small` / `multilingual`, `small-en`, `base-en`)."""
        if tier not in cls.MODELS:
            raise ValueError(f"Unknown tier {tier!r}. Choose from {sorted(cls.MODELS)}.")
        return cls(
            model_id=cls.MODELS[tier],
            backend=backend,
            onnx_filename=onnx_filename,
            max_length=max_length,
            threads=threads,
        )

    def __init__(
        self,
        model_id: str = "Tamarillo/ai-text-forensics-guard-tiny-en",
        backend: str = "onnx",
        onnx_filename: str | None = None,
        max_length: int = 2048,
        threads: int = 4,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.model_id = self.MODELS.get(model_id, model_id)
        self.backend = backend
        self.max_length = max_length
        resolved_onnx = onnx_filename or default_text_forensics_onnx_filename(self.model_id)
        self.onnx_filename = resolved_onnx
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        self.temperature = 1.0
        try:
            cal_p = hf_hub_download(self.model_id, "calibration.json")
            self.temperature = float(json.loads(open(cal_p, encoding="utf-8").read()).get("temperature", 1.0))
        except Exception:
            pass

        if backend == "onnx":
            import onnxruntime as ort

            onnx_path = hf_hub_download(self.model_id, resolved_onnx)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self.model = None
        elif backend == "pytorch":
            from transformers import AutoModelForSequenceClassification

            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id, attn_implementation="eager"
            ).eval()
            self.session = None
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

    def detect(self, text: str, threshold: float = 0.50) -> ForensicsResult:
        if not text or not text.strip():
            return ForensicsResult("human", False, 0.0, 1.0, self.temperature)
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            return_tensors="np" if self.backend == "onnx" else "pt",
        )
        if self.backend == "onnx":
            logits = self.session.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0][0]
        else:
            import torch

            with torch.no_grad():
                logits = self.model(**enc).logits[0].float().numpy()
        return decode_binary_forensics(logits, "ai_generated", "human", self.temperature, threshold)


class AIImageForensicsGuard:
    """Zero-PyTorch ONNX AI-generated image detector (`Tamarillo/ai-image-forensics-guard-*` v3)."""

    def __init__(
        self,
        model_id: str = "Tamarillo/ai-image-forensics-guard-tiny",
        onnx_filename: str = "onnx/model_fp16.onnx",
        image_size: int | None = None,
        threads: int = 4,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        self.model_id = model_id
        onnx_path = hf_hub_download(model_id, onnx_filename)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        if image_size is not None:
            self.image_size = int(image_size)
        elif isinstance(inp.shape, (list, tuple)) and len(inp.shape) >= 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
            self.image_size = int(inp.shape[2])
        else:
            self.image_size = 224 if "small" in model_id else 384

    def detect(self, image: Any, threshold: float = 0.50) -> ForensicsResult:
        pixel_values = preprocess_image_rgb(image, size=self.image_size)
        logits = self.session.run(None, {self.input_name: pixel_values})[0][0]
        # Tamarillo/ai-image-forensics-guard-* uses id2label={0: "artificial", 1: "human"}
        return decode_binary_forensics(logits, "artificial", "human", 1.0, threshold, pos_idx=0)


class VoiceDeepfakeGuard:
    """Zero-PyTorch ONNX 16 kHz audio deepfake detector (`Tamarillo/voice-deepfake-guard-*` v3)."""

    def __init__(
        self,
        model_id: str = "Tamarillo/voice-deepfake-guard-tiny-en",
        onnx_filename: str = "onnx/model_quantized.onnx",
        threads: int = 4,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        self.model_id = model_id
        onnx_path = hf_hub_download(model_id, onnx_filename)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, waveform_16k: np.ndarray, threshold: float = 0.50) -> ForensicsResult:
        arr = normalize_waveform_16k(waveform_16k)
        logits = self.session.run(None, {self.input_name: arr})[0][0]
        # Tamarillo/voice-deepfake-guard-* uses id2label={0: "fake", 1: "real"}
        return decode_binary_forensics(logits, "fake", "real", 1.0, threshold, pos_idx=0)
