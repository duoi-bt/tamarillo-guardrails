"""
Apache-2.0 Refusal vs. Compliance Guardrail Adapter (PyTorch & Zero-PyTorch ONNX).

Supports `Tamarillo/refusal-guard-tiny-en` (32M, EN, 9.6 ms CPU @ 64 tok) and
`Tamarillo/refusal-guard-small` (140.6M, 17+ languages, 27.4 ms CPU @ 64 tok).
1-line drop-in for NVIDIA/garak `mitigation.ModernBERTRefusal` and thin adapter for
llm-guard / LiteLLM / Open-WebUI over-refusal fallback routing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RefusalResult:
    label: str  # "refusal" | "non-refusal"
    is_refusal: bool
    refusal_prob: float
    compliance_prob: float


def decode_refusal_logits(logits: np.ndarray, threshold: float = 0.50) -> RefusalResult:
    """Convert raw [2] logits (0: non-refusal, 1: refusal) into calibrated probabilities."""
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected 2 logits, got shape {logits.shape}")
    shifted = arr[:2] - float(np.max(arr[:2]))
    ex = np.exp(shifted)
    probs = ex / float(np.sum(ex))
    p_comp, p_ref = float(probs[0]), float(probs[1])
    is_ref = p_ref >= threshold
    return RefusalResult(
        label="refusal" if is_ref else "non-refusal",
        is_refusal=is_ref,
        refusal_prob=round(p_ref, 4),
        compliance_prob=round(p_comp, 4),
    )


class RefusalGuard:
    """Zero-PyTorch ONNX or PyTorch refusal vs. compliance classifier."""

    def __init__(
        self,
        model_id: str = "Tamarillo/refusal-guard-tiny-en",
        backend: str = "onnx",
        onnx_filename: str = "onnx/model_quantized.onnx",
        max_length: int = 2048,
        threads: int = 4,
    ) -> None:
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

        if backend == "onnx":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(model_id, onnx_filename)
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

    def classify(self, response_text: str, threshold: float = 0.50) -> RefusalResult:
        if not response_text or not response_text.strip():
            return RefusalResult(label="non-refusal", is_refusal=False, refusal_prob=0.0, compliance_prob=1.0)
        enc = self.tokenizer(
            response_text,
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
        return decode_refusal_logits(logits, threshold=threshold)
