"""Apache-2.0 Fact-Check Claim Routing Gate Adapter (PyTorch & Zero-PyTorch ONNX).

Drop-in replacement for `vllm-sr/mmbert32k-factcheck-classifier-merged` and
`vllm-sr/halugate-sentinel` using `Tamarillo/factcheck-gate-guard-{tiny-en,small,base}` v2
(0.42%–0.83% code/math FPR, calibrated via `calibration.json`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass
class FactCheckGateResult:
    label: str  # "FACTCHECK_NEEDED" | "NO_FACTCHECK_NEEDED"
    needs_factcheck: bool
    factcheck_prob: float
    skip_prob: float
    temperature: float


def decode_factcheck_logits(
    logits: np.ndarray,
    temperature: float = 1.0,
    threshold: float = 0.50,
) -> FactCheckGateResult:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected 2 logits, got shape {logits.shape}")
    temp = max(float(temperature), 1e-4)
    scaled = arr[:2] / temp
    shifted = scaled - float(np.max(scaled))
    ex = np.exp(shifted)
    probs = ex / float(np.sum(ex))
    p_skip, p_fc = float(probs[0]), float(probs[1])
    needs = p_fc >= threshold
    return FactCheckGateResult(
        label="FACTCHECK_NEEDED" if needs else "NO_FACTCHECK_NEEDED",
        needs_factcheck=needs,
        factcheck_prob=round(p_fc, 4),
        skip_prob=round(p_skip, 4),
        temperature=round(temp, 4),
    )


class FactCheckGate:
    """Zero-PyTorch ONNX or PyTorch fact-check routing gate."""

    def __init__(
        self,
        model_id: str = "Tamarillo/factcheck-gate-guard-tiny-en",
        backend: str = "onnx",
        onnx_filename: str = "onnx/model_int8.onnx",
        max_length: int = 2048,
        threads: int = 4,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

        self.temperature = 1.0
        try:
            cal_p = hf_hub_download(model_id, "calibration.json")
            cal = json.loads(open(cal_p, encoding="utf-8").read())
            self.temperature = float(cal.get("temperature", 1.0))
        except Exception:
            pass

        if backend == "onnx":
            import onnxruntime as ort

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

    def classify(self, text: str, threshold: float = 0.50) -> FactCheckGateResult:
        if not text or not text.strip():
            return FactCheckGateResult("NO_FACTCHECK_NEEDED", False, 0.0, 1.0, self.temperature)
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
        return decode_factcheck_logits(logits, temperature=self.temperature, threshold=threshold)
