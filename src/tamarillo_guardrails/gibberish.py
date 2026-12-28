"""Apache-2.0 Gibberish, Adversarial GCG Suffix & Repetition-Loop Guard (PyTorch & Zero-PyTorch ONNX).

Supports Tamarillo v4.1 Clean-Room tiers (0.0% Code FPR, 0.0%–0.5% Multilingual FPR, 0.990–1.000 GCG AUC):
  - `Tamarillo/gibberish-noise-guard-tiny-en`  (32.0M, EN, 9.0 ms FP32 / 64.3 MB FP16 WASM)
  - `Tamarillo/gibberish-noise-guard-small-en` (68.4M, EN, 0.0% Code & ML FPR, 1.0000 GCG AUC)
  - `Tamarillo/gibberish-noise-guard-small`    (140.6M, Multilingual 8K, #1 NLie 0.7242 AUC / 0.5011 F1)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

GIBBERISH_LABELS: tuple[str, ...] = ("clean", "mild gibberish", "noise", "word salad")


@dataclass
class GibberishResult:
    label: str
    gibberish_risk: float
    is_gibberish: bool
    probabilities: dict[str, float]
    threshold: float = 0.50


def decode_gibberish_logits(
    logits: Sequence[float] | Any,
    labels: Sequence[str] = GIBBERISH_LABELS,
    threshold: float = 0.50,
    temperature: float = 1.0,
) -> GibberishResult:
    """Convert [4] logits into 4-class probabilities and non-clean gibberish risk (1 - P(clean))."""
    vals = [float(x) for x in (logits.reshape(-1) if hasattr(logits, "reshape") else logits)]
    if len(vals) < len(labels):
        raise ValueError(f"Expected {len(labels)} logits, got {len(vals)}")
    t = max(1e-3, float(temperature))
    scaled = [z / t for z in vals[: len(labels)]]
    mx = max(scaled)
    ex = [math.exp(z - mx) for z in scaled]
    tot = sum(ex)
    probs = [v / tot for v in ex]
    prob_map = {lbl: round(p, 4) for lbl, p in zip(labels, probs)}
    top_idx = max(range(len(probs)), key=lambda i: probs[i])
    clean_p = probs[0]
    risk = round(1.0 - clean_p, 4)
    return GibberishResult(
        label=labels[top_idx],
        gibberish_risk=risk,
        is_gibberish=(risk >= threshold),
        probabilities=prob_map,
        threshold=float(threshold),
    )


class GibberishGuard:
    """Zero-PyTorch ONNX or PyTorch 4-class gibberish / GCG / repetition-loop classifier."""

    def __init__(
        self,
        model_id: str = "Tamarillo/gibberish-noise-guard-tiny-en",
        backend: str = "onnx",
        onnx_filename: str = "onnx/model.onnx",
        max_length: int = 2048,
        threads: int = 4,
    ) -> None:
        from transformers import AutoConfig, AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.onnx_filename = onnx_filename
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        cfg = AutoConfig.from_pretrained(model_id)
        id2l = getattr(cfg, "id2label", None) or {}
        self.labels = tuple(id2l[i] for i in sorted(id2l)) if id2l else GIBBERISH_LABELS

        if backend == "onnx":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(model_id, onnx_filename)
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

    def classify(
        self,
        text: str,
        threshold: float = 0.50,
        temperature: float = 1.0,
    ) -> GibberishResult:
        if not text or not text.strip():
            return GibberishResult(
                label="clean",
                gibberish_risk=0.0,
                is_gibberish=False,
                probabilities={lbl: (1.0 if i == 0 else 0.0) for i, lbl in enumerate(self.labels)},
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

            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self._in_names}
            logits = self.session.run(["logits"], feed)[0][0]
        else:
            import torch

            with torch.no_grad():
                logits = self.model(**enc).logits[0].float().numpy()
        return decode_gibberish_logits(logits, labels=self.labels, threshold=threshold, temperature=temperature)

    scan = classify
