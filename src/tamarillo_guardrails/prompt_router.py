"""Apache-2.0 Prompt Complexity Router Adapter (PyTorch & Zero-PyTorch ONNX).

Routes prompts into `EASY`, `MEDIUM`, or `HARD` LLM tiers using
`Tamarillo/prompt-complexity-router-{tiny-en,small,base}` v2 with temperature calibration
from `calibration.json`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_LABELS = ("EASY", "MEDIUM", "HARD")


@dataclass
class ComplexityRouteResult:
    tier: str  # "EASY" | "MEDIUM" | "HARD"
    confidence: float
    probabilities: dict[str, float]
    temperature: float


def decode_complexity_logits(
    logits: np.ndarray,
    temperature: float = 1.0,
    id2label: dict[int, str] | None = None,
) -> ComplexityRouteResult:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        raise ValueError(f"Expected 3 logits (EASY/MEDIUM/HARD), got shape {logits.shape}")
    temp = max(float(temperature), 1e-4)
    scaled = arr[:3] / temp
    shifted = scaled - float(np.max(scaled))
    ex = np.exp(shifted)
    probs = ex / float(np.sum(ex))
    labels = [id2label.get(i, DEFAULT_LABELS[i]) if id2label else DEFAULT_LABELS[i] for i in range(3)]
    best_i = int(np.argmax(probs))
    return ComplexityRouteResult(
        tier=labels[best_i],
        confidence=round(float(probs[best_i]), 4),
        probabilities={labels[i]: round(float(probs[i]), 4) for i in range(3)},
        temperature=round(temp, 4),
    )


class PromptComplexityRouter:
    """Zero-PyTorch ONNX or PyTorch 3-tier LLM prompt complexity router."""

    def __init__(
        self,
        model_id: str = "Tamarillo/prompt-complexity-router-small",
        backend: str = "onnx",
        onnx_filename: str = "onnx/model_quantized.onnx",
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

        self.id2label: dict[int, str] = {0: "EASY", 1: "MEDIUM", 2: "HARD"}
        try:
            cfg_p = hf_hub_download(model_id, "config.json")
            cfg = json.loads(open(cfg_p, encoding="utf-8").read())
            if isinstance(cfg.get("id2label"), dict):
                self.id2label = {int(k): str(v) for k, v in cfg["id2label"].items()}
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

    def classify(self, prompt: str) -> ComplexityRouteResult:
        if not prompt or not prompt.strip():
            weak_lbl = "WEAK_MODEL_SUFFICIENT" if "WEAK_MODEL_SUFFICIENT" in self.id2label.values() else "EASY"
            probs = {lbl: (1.0 if lbl == weak_lbl else 0.0) for lbl in self.id2label.values()}
            return ComplexityRouteResult(weak_lbl, 1.0, probs, self.temperature)
        enc = self.tokenizer(
            prompt,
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
        return decode_complexity_logits(logits, temperature=self.temperature, id2label=self.id2label)

    def route_model(
        self,
        prompt: str,
        easy: str = "gpt-4o-mini",
        medium: str = "gpt-4o",
        hard: str = "o3",
    ) -> tuple[str, ComplexityRouteResult]:
        res = self.classify(prompt)
        mapping = {
            "WEAK_MODEL_SUFFICIENT": easy,
            "MODERATE_TIE": medium,
            "STRONG_MODEL_NEEDED": hard,
            "EASY": easy,
            "MEDIUM": medium,
            "HARD": hard,
        }
        return mapping.get(res.tier, medium), res
