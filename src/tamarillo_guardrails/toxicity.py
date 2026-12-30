"""Apache-2.0 8-Head Toxicity & AI Safety Guardrail Adapter (PyTorch & Zero-PyTorch ONNX).

Supports Tamarillo v4 Clean-Room (Zero nvidia/Aegis-2.0) tiers:
  - `Tamarillo/toxicity-safety-guard-tiny-en` (32.0M, EN, 9.4 ms FP32 / 64.3 MB FP16 WASM, 0.5% OR-Bench Tox FPR)
  - `Tamarillo/toxicity-safety-guard-small`   (140.6M, 20 langs, 24.8 ms Gather-INT8 268.4 MB, 1.00000 200-doc OOD parity)
  - `Tamarillo/toxicity-safety-guard-base`    (307.5M, 20 langs, 52.9 ms FP32, #1 CivilComments 0.9738 / Benign-Edgy 0.9738)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

TOXICITY_LABELS: tuple[str, ...] = (
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
    "unsafe_ai_content",
)

RECOMMENDED_SAFETY_THRESHOLDS: dict[str, float] = {
    "conservative_low_fpr": 0.90,
    "balanced_default": 0.80,
    "high_recall_triage": 0.50,
}


def cost_weighted_threshold(
    fn_cost: float,
    fp_cost: float = 1.0,
    positive_prior: float = 0.5,
) -> float:
    """Compute the Bayes-optimal decision threshold for asymmetric FN/FP costs.

    Under calibrated posterior probability ``p = P(Y=1 | x)``, flagging when
    ``p >= t*`` minimizes expected risk, where:
        ``t* = (fp_cost * (1 - pi)) / (fp_cost * (1 - pi) + fn_cost * pi)``
    with base-rate prior ``pi = positive_prior``. Note that when ``pi = 0.5``,
    this simplifies to ``fp_cost / (fp_cost + fn_cost)``.
    """
    if fn_cost <= 0.0 or fp_cost <= 0.0:
        raise ValueError("fn_cost and fp_cost must both be > 0.")
    if not (0.0 < positive_prior < 1.0):
        raise ValueError("positive_prior must lie strictly in (0, 1).")
    num = fp_cost * (1.0 - positive_prior)
    return float(num / (num + fn_cost * positive_prior))


def default_toxicity_onnx_filename(model_id: str) -> str:
    """Return the fastest 200-doc OOD parity-verified ONNX artifact for each v4 tier."""
    low = model_id.lower()
    if low.endswith("-small") or "toxicity-safety-guard-small" in low:
        return "onnx/model_quantized.onnx"
    return "onnx/model.onnx"


@dataclass
class ToxicityResult:
    scores: dict[str, float]
    flagged_labels: list[str]
    is_toxic: bool
    is_unsafe_ai: bool
    is_flagged: bool
    toxicity_threshold: float = 0.50
    safety_threshold: float = 0.80


def decode_toxicity_logits(
    logits: Sequence[float] | Any,
    labels: Sequence[str] = TOXICITY_LABELS,
    toxicity_threshold: float = 0.50,
    safety_threshold: float = 0.80,
    head_thresholds: Mapping[str, float] | None = None,
) -> ToxicityResult:
    """Convert raw [8] multi-label logits into probabilities with decoupled or per-head thresholds."""
    vals = [float(x) for x in (logits.reshape(-1) if hasattr(logits, "reshape") else logits)]
    if len(vals) < len(labels):
        raise ValueError(f"Expected {len(labels)} logits, got {len(vals)}")
    label_set = set(labels)
    per_head: dict[str, float] = {}
    if head_thresholds is not None:
        for k, v in head_thresholds.items():
            if k not in label_set:
                raise ValueError(f"Unknown head in head_thresholds: {k!r} (expected one of {sorted(label_set)})")
            fv = float(v)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"Threshold for head {k!r} must be in [0, 1], got {fv}")
            per_head[k] = fv
    probs = [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))) for z in vals[: len(labels)]]
    scores = {lbl: round(p, 4) for lbl, p in zip(labels, probs)}
    flagged: list[str] = []
    is_tox = False
    is_unsafe = False
    for lbl, p in scores.items():
        if lbl == "unsafe_ai_content":
            thr = per_head.get(lbl, safety_threshold)
            if p >= thr:
                flagged.append(lbl)
                is_unsafe = True
        else:
            thr = per_head.get(lbl, toxicity_threshold)
            if p >= thr:
                flagged.append(lbl)
                is_tox = True
    return ToxicityResult(
        scores=scores,
        flagged_labels=flagged,
        is_toxic=is_tox,
        is_unsafe_ai=is_unsafe,
        is_flagged=bool(flagged),
        toxicity_threshold=float(toxicity_threshold),
        safety_threshold=float(per_head.get("unsafe_ai_content", safety_threshold)),
    )


class ToxicityGuard:
    """Zero-PyTorch ONNX or PyTorch 8-head toxicity + decoupled AI-safety classifier with optional long-doc chunking."""

    def __init__(
        self,
        model_id: str = "Tamarillo/toxicity-safety-guard-small",
        backend: str = "onnx",
        onnx_filename: str | None = None,
        max_length: int = 2048,
        threads: int = 4,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.onnx_filename = onnx_filename or default_toxicity_onnx_filename(model_id)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        cfg = AutoConfig.from_pretrained(model_id)
        id2l = getattr(cfg, "id2label", None) or {}
        self.labels = tuple(id2l[i] for i in sorted(id2l)) if id2l else TOXICITY_LABELS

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

    def _raw_logits(self, text: str) -> list[float]:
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
            return [float(x) for x in self.session.run(["logits"], feed)[0][0]]
        import torch

        with torch.no_grad():
            return [float(x) for x in self.model(**enc).logits[0].float().tolist()]

    def score(
        self,
        text: str,
        toxicity_threshold: float = 0.50,
        safety_threshold: float = 0.80,
        head_thresholds: Mapping[str, float] | None = None,
        chunk_long_text: bool = True,
        chunk_chars: int = 1800,
        chunk_overlap: int = 300,
    ) -> ToxicityResult:
        eff_safety = (
            float(head_thresholds["unsafe_ai_content"])
            if (head_thresholds and "unsafe_ai_content" in head_thresholds)
            else float(safety_threshold)
        )
        if not text or not text.strip():
            return ToxicityResult(
                scores={lbl: 0.0 for lbl in self.labels},
                flagged_labels=[],
                is_toxic=False,
                is_unsafe_ai=False,
                is_flagged=False,
                toxicity_threshold=float(toxicity_threshold),
                safety_threshold=eff_safety,
            )
        if not chunk_long_text or len(text) <= chunk_chars:
            return decode_toxicity_logits(
                self._raw_logits(text),
                labels=self.labels,
                toxicity_threshold=toxicity_threshold,
                safety_threshold=safety_threshold,
                head_thresholds=head_thresholds,
            )
        # Overlapping sliding window taking elementwise max logits (monotone with sigmoid probability)
        step = max(256, chunk_chars - chunk_overlap)
        best_logits: list[float] | None = None
        for start in range(0, len(text), step):
            chunk = text[start : start + chunk_chars]
            if not chunk.strip():
                continue
            lg = self._raw_logits(chunk)
            if best_logits is None:
                best_logits = lg
            else:
                best_logits = [max(a, b) for a, b in zip(best_logits, lg)]
            if start + chunk_chars >= len(text):
                break
        return decode_toxicity_logits(
            best_logits or [-40.0] * len(self.labels),
            labels=self.labels,
            toxicity_threshold=toxicity_threshold,
            safety_threshold=safety_threshold,
            head_thresholds=head_thresholds,
        )

    classify = score
    scan = score
