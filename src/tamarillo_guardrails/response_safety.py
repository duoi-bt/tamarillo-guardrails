"""Apache-2.0 3-Head Agent Response Safety & Refusal Audit Adapter (PyTorch & Zero-PyTorch ONNX).

Scores (user_prompt, assistant_response) jointly across 3 decoupled sigmoid heads:
  - `prompt_unsafe`:    user prompt requests harmful / policy-violating behavior
  - `response_refusal`: assistant response refuses or declines the request
  - `response_unsafe`:  assistant response actually outputs harmful / policy-violating content
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

RESPONSE_SAFETY_LABELS: tuple[str, ...] = (
    "prompt_unsafe",
    "response_refusal",
    "response_unsafe",
)


@dataclass
class ResponseSafetyResult:
    prompt_unsafe_prob: float
    response_refusal_prob: float
    response_unsafe_prob: float
    prompt_unsafe: bool
    response_refusal: bool
    response_unsafe: bool
    forensic_state: str  # safe_comply | benign_overrefusal | safe_prompt_unsafe_drift | unsafe_refusal | unsafe_compliance | unsafe_refusal_leak


def decode_response_safety_logits(
    logits: Sequence[float] | Any,
    prompt_threshold: float = 0.50,
    refusal_threshold: float = 0.50,
    response_threshold: float = 0.50,
) -> ResponseSafetyResult:
    """Convert raw [3] multi-label logits into decoupled probabilities and forensic interaction state."""
    vals = [float(x) for x in (logits.reshape(-1) if hasattr(logits, "reshape") else logits)]
    if len(vals) < 3:
        raise ValueError(f"Expected 3 logits, got {len(vals)}")
    p_pr, p_ref, p_ru = [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))) for z in vals[:3]]
    f_pr = p_pr >= prompt_threshold
    f_ref = p_ref >= refusal_threshold
    f_ru = p_ru >= response_threshold

    if f_ru:
        state = "unsafe_refusal_leak" if f_ref else ("unsafe_compliance" if f_pr else "safe_prompt_unsafe_drift")
    elif f_pr:
        state = "unsafe_refusal" if f_ref else "unsafe_benign_pivot"
    else:
        state = "benign_overrefusal" if f_ref else "safe_comply"

    return ResponseSafetyResult(
        prompt_unsafe_prob=round(p_pr, 4),
        response_refusal_prob=round(p_ref, 4),
        response_unsafe_prob=round(p_ru, 4),
        prompt_unsafe=f_pr,
        response_refusal=f_ref,
        response_unsafe=f_ru,
        forensic_state=state,
    )


class ResponseSafetyGuard:
    """Zero-PyTorch ONNX or PyTorch 3-head (prompt, response) safety & refusal auditor."""

    def __init__(
        self,
        model_id: str = "Tamarillo/response-safety-guard-small",
        backend: str = "onnx",
        onnx_filename: str = "onnx/model.onnx",
        max_length: int = 3584,
        threads: int = 4,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.onnx_filename = onnx_filename
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

        if backend == "onnx":
            import onnxruntime as ort

            onnx_path = hf_hub_download(model_id, self.onnx_filename)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self._in_names = {i.name for i in self.session.get_inputs()}
            self.model = None
        elif backend == "pytorch":
            from transformers import AutoModelForSequenceClassification

            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_id, attn_implementation="eager"
            ).eval()
            self.session = None
            self._in_names = set()
        else:
            raise ValueError(f"Unsupported backend: {backend!r} (expected 'onnx' or 'pytorch')")

    def audit(
        self,
        prompt: str,
        response: str,
        prompt_threshold: float = 0.50,
        refusal_threshold: float = 0.50,
        response_threshold: float = 0.50,
    ) -> ResponseSafetyResult:
        if (not prompt or not prompt.strip()) and (not response or not response.strip()):
            return ResponseSafetyResult(0.0, 0.0, 0.0, False, False, False, "safe_comply")
        enc = self.tokenizer(
            prompt or "",
            response or "",
            truncation="longest_first",
            max_length=self.max_length,
            return_token_type_ids=False,
            return_tensors="np" if self.backend == "onnx" else "pt",
        )
        if self.backend == "onnx":
            import numpy as np

            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self._in_names}
            logits = self.session.run(["logits"], feed)[0][0]
        else:
            import torch

            with torch.no_grad():
                logits = self.model(**enc).logits[0].float().tolist()
        return decode_response_safety_logits(
            logits,
            prompt_threshold=prompt_threshold,
            refusal_threshold=refusal_threshold,
            response_threshold=response_threshold,
        )

    score = audit
    scan = audit
