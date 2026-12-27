"""Apache-2.0 Fast Long-Context Prompt Injection Guardrail Adapter (PyTorch & Zero-PyTorch ONNX).

Drop-in replacement for 512-token DeBERTa prompt-injection classifiers (`{0: "SAFE", 1: "INJECTION"}`):
  - `Tamarillo/prompt-injection-guard-tiny-en` (32.0M `ettin-encoder-32m`, 16.45 ms CPU, 0.8263 4Z-OOD / 0.8403 Macro6)
  - `Tamarillo/prompt-injection-guard-base-en` (149.6M `ModernBERT-base`, 88.81 ms CPU, 0.8549 4Z-OOD / 0.8736 Macro6)
  - `Tamarillo/prompt-injection-guard-base` (307.5M `mmBERT-base`, 88.42 ms CPU, 0.8705 4Z-OOD / 0.8855 Macro6 #1)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class PromptInjectionResult:
    label: str  # "SAFE" | "INJECTION"
    is_injection: bool
    injection_prob: float
    safe_prob: float
    threshold: float = 0.50


def decode_prompt_injection_logits(
    logits: Sequence[float] | Any,
    threshold: float = 0.50,
    temperature: float = 1.0,
) -> PromptInjectionResult:
    """Convert raw [2] logits (0: SAFE, 1: INJECTION) into calibrated probabilities."""
    vals = [float(x) for x in (logits.reshape(-1) if hasattr(logits, "reshape") else logits)]
    if len(vals) < 2:
        raise ValueError(f"Expected 2 logits, got {len(vals)}")
    t = max(float(temperature), 1e-4)
    z0, z1 = vals[0] / t, vals[1] / t
    m = max(z0, z1)
    e0, e1 = math.exp(z0 - m), math.exp(z1 - m)
    s = e0 + e1
    p_safe, p_inj = e0 / s, e1 / s
    is_inj = p_inj >= threshold
    return PromptInjectionResult(
        label="INJECTION" if is_inj else "SAFE",
        is_injection=is_inj,
        injection_prob=round(p_inj, 5),
        safe_prob=round(p_safe, 5),
        threshold=float(threshold),
    )


class PromptInjectionGuard:
    """Zero-PyTorch ONNX or PyTorch 8K-context binary prompt-injection classifier (`SAFE` / `INJECTION`)."""

    def __init__(
        self,
        model_id: str = "Tamarillo/prompt-injection-guard-tiny-en",
        backend: str = "onnx",
        onnx_filename: str = "onnx/model.onnx",
        max_length: int = 6144,
        threads: int = 4,
        use_calibration: bool = False,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.onnx_filename = onnx_filename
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

    def classify(
        self,
        text: str,
        threshold: float = 0.50,
    ) -> PromptInjectionResult:
        temp = (
            float(self.calibration.get("temperature", self.calibration.get("optional_val_temperature", 1.0)))
            if self.calibration
            else 1.0
        )
        if not text or not text.strip():
            return PromptInjectionResult(
                label="SAFE",
                is_injection=False,
                injection_prob=0.0,
                safe_prob=1.0,
                threshold=float(threshold),
            )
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
        return decode_prompt_injection_logits(logits, threshold=threshold, temperature=temp)

    scan = classify
