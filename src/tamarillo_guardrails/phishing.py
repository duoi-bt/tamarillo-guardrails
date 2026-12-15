"""Apache-2.0 Unified Email, URL & AgentPhishing Guardrail Adapter (PyTorch & Zero-PyTorch ONNX).

Supports:
  - `Tamarillo/phishing-guard-tiny-en` (32.0M, EN, 9.6 ms URLs / 30.9 ms 256-tok emails on CPU FP32 ONNX)
  - `Tamarillo/phishing-guard-small`   (140.6M, 10 langs, 0.957 4-OOD AUC, 0.7% Transactional FPR, 256 MB Gather-INT8)
  - `Tamarillo/phishing-guard-base`    (307.5M, 10 langs, #1 0.973 4-OOD AUC / 0.880 F1@0.50, 611 MB Gather-INT8)
Includes optional per-modality calibration (`calibration.json`) for `email`, `url`, and `agent_tool_output`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class PhishingResult:
    label: str  # "benign" | "phishing"
    is_phishing: bool
    phishing_prob: float
    benign_prob: float
    threshold: float = 0.50


def decode_phishing_logits(
    logits: Sequence[float] | Any,
    threshold: float = 0.50,
    temperature: float = 1.0,
) -> PhishingResult:
    """Convert raw [2] logits (0: benign, 1: phishing) into calibrated probabilities."""
    vals = [float(x) for x in (logits.reshape(-1) if hasattr(logits, "reshape") else logits)]
    if len(vals) < 2:
        raise ValueError(f"Expected 2 logits, got {len(vals)}")
    t = max(float(temperature), 1e-4)
    z0, z1 = vals[0] / t, vals[1] / t
    m = max(z0, z1)
    e0, e1 = math.exp(z0 - m), math.exp(z1 - m)
    s = e0 + e1
    p_benign, p_phish = e0 / s, e1 / s
    is_phish = p_phish >= threshold
    return PhishingResult(
        label="phishing" if is_phish else "benign",
        is_phishing=is_phish,
        phishing_prob=round(p_phish, 5),
        benign_prob=round(p_benign, 5),
        threshold=float(threshold),
    )


def _default_onnx_filename(model_id: str) -> str:
    """Select the fastest 100%-parity ONNX artifact available for each Tamarillo size."""
    return "onnx/model.onnx" if "tiny" in model_id.lower() else "onnx/model_quantized.onnx"


class PhishingGuard:
    """Zero-PyTorch ONNX or PyTorch unified Email + URL + AgentPhishing classifier."""

    def __init__(
        self,
        model_id: str = "Tamarillo/phishing-guard-small",
        backend: str = "onnx",
        onnx_filename: str | None = None,
        max_length: int = 2048,
        threads: int = 4,
        use_calibration: bool = False,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.onnx_filename = onnx_filename or _default_onnx_filename(model_id)
        self.max_length = max_length
        self.use_calibration = use_calibration
        self.calibration: dict[str, Any] | None = None
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

        if use_calibration:
            cal_path = hf_hub_download(model_id, "calibration.json")
            with open(cal_path, encoding="utf-8") as fh:
                self.calibration = json.load(fh)

        if backend == "onnx":
            import onnxruntime as ort

            onnx_path = hf_hub_download(model_id, self.onnx_filename)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self.model = None
        elif backend == "pytorch":
            from transformers import AutoModelForSequenceClassification

            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_id, attn_implementation="eager"
            ).eval()
            self.session = None
        else:
            raise ValueError(f"Unsupported backend: {backend!r} (expected 'onnx' or 'pytorch')")

    def _resolve_cal(self, modality: str, threshold: float | None) -> tuple[float, float]:
        if self.calibration is not None:
            temp = float(self.calibration.get("temperature", 1.0))
            if threshold is None:
                by_mod = self.calibration.get("by_modality", {})
                slot = by_mod.get(modality) or by_mod.get("overall") or {}
                thr = float(slot.get("val_opt_thr", 0.50))
            else:
                thr = float(threshold)
            return temp, thr
        return 1.0, 0.50 if threshold is None else float(threshold)

    def classify(
        self,
        text: str,
        modality: str = "email",
        threshold: float | None = None,
    ) -> PhishingResult:
        temp, thr = self._resolve_cal(modality, threshold)
        if not text or not text.strip():
            return PhishingResult(label="benign", is_phishing=False, phishing_prob=0.0, benign_prob=1.0, threshold=thr)
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            return_tensors="np" if self.backend == "onnx" else "pt",
        )
        if self.backend == "onnx":
            import numpy as np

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
                logits = self.model(**enc).logits[0].float().tolist()
        return decode_phishing_logits(logits, threshold=thr, temperature=temp)
