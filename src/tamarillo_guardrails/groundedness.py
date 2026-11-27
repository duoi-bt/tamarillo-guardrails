"""Drop-in Apache-2.0 Token-Span RAG & Agent Groundedness Verifier (PyTorch & Zero-PyTorch ONNX).

Replaces `vectara/hallucination_evaluation_model` (requires `trust_remote_code=True`, English-only, no ONNX)
and pairs 1-to-1 with `KRLabsOrg/lettucedect-v2-mmbert-base` using standard `ModernBertForTokenClassification`.

Models (`huggingface.co/Tamarillo`):
  - `Tamarillo/groundedness-guard-tiny-en` (32.0M, EN, 61 MB FP16 ONNX, 11.1 ms CPU @ 64 tok)
  - `Tamarillo/groundedness-guard-small`   (140.6M, 14 langs, 256 MB Gather-INT8 ONNX, 26.8 ms CPU @ 64 tok)
  - `Tamarillo/groundedness-guard-base`    (307.5M, 14 langs, flagship 3-OOD Mean 0.840 / 4-Core 0.853 AUC)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class HallucinatedSpan:
    start: int
    end: int
    text: str
    max_prob: float


@dataclass
class GroundednessResult:
    consistent_score: float
    hallucinated_score: float
    peak_token_hal_prob: float
    hallucinated_spans: list[HallucinatedSpan]

    @property
    def is_grounded(self) -> bool:
        return self.consistent_score >= 0.5


def topk_lme_score(z_hal: np.ndarray, k: int = 6, beta: float = 2.0) -> tuple[float, float]:
    """Compute calibrated (consistent_score, peak_token_hal_prob) from hypothesis hallucination logits."""
    if z_hal.size == 0:
        return 1.0, 0.0
    z = np.asarray(z_hal, dtype=np.float64)
    top_z = np.sort(z)[::-1][: min(k, z.size)]
    scaled = beta * top_z
    mx = float(np.max(scaled))
    lme = (mx + math.log(float(np.mean(np.exp(scaled - mx))))) / beta
    p_hal = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, lme))))
    z_max = float(top_z[0])
    p_peak = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z_max))))
    return 1.0 - p_hal, p_peak


def merge_hallucinated_spans(
    response: str,
    hyp_indices: list[int],
    offsets: list[list[int] | tuple[int, int]],
    p_hal: np.ndarray,
    threshold: float = 0.5,
) -> list[HallucinatedSpan]:
    """Merge contiguous hallucinated subword tokens into clean character-level spans."""
    spans: list[HallucinatedSpan] = []
    for idx in hyp_indices:
        prob = float(p_hal[idx])
        if prob < threshold:
            continue
        s, e = int(offsets[idx][0]), int(offsets[idx][1])
        if e <= s:
            continue
        if spans and s <= spans[-1].end + 1:
            spans[-1].end = max(spans[-1].end, e)
            spans[-1].text = response[spans[-1].start : spans[-1].end]
            spans[-1].max_prob = round(max(spans[-1].max_prob, prob), 4)
        else:
            spans.append(HallucinatedSpan(start=s, end=e, text=response[s:e], max_prob=round(prob, 4)))
    return spans


class GroundednessGuard:
    """Zero-`trust_remote_code` RAG & agent groundedness verifier supporting PyTorch and CPU ONNX."""

    def __init__(
        self,
        model_id: str = "Tamarillo/groundedness-guard-small",
        backend: str = "onnx",
        onnx_filename: str = "onnx/model.onnx",
        device: str = "cpu",
        max_length: int = 3584,
        intra_op_threads: int = 4,
    ) -> None:
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.backend = backend.lower()
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self._sess: Any = None
        self._model: Any = None
        self._device = device

        if self.backend == "onnx":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(model_id, onnx_filename)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra_op_threads
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        elif self.backend == "torch":
            from transformers import AutoModelForTokenClassification

            self._model = AutoModelForTokenClassification.from_pretrained(model_id).to(device).eval()
        else:
            raise ValueError(f"Unsupported backend={backend!r}; choose 'onnx' or 'torch'.")

    def verify(self, context: str, response: str, threshold: float = 0.5) -> GroundednessResult:
        """Score factual consistency of `response` against `context` and localize hallucinated spans."""
        ret_t = "np" if self.backend == "onnx" else "pt"
        try:
            enc = self.tokenizer(
                context,
                response,
                truncation="only_first",
                max_length=self.max_length,
                return_token_type_ids=False,
                return_offsets_mapping=True,
                return_tensors=ret_t,
            )
        except ValueError:
            enc = self.tokenizer(
                context,
                response,
                truncation="longest_first",
                max_length=self.max_length,
                return_token_type_ids=False,
                return_offsets_mapping=True,
                return_tensors=ret_t,
            )

        offsets = enc.pop("offset_mapping")[0].tolist()
        seq_ids = enc.sequence_ids(0)

        if self.backend == "onnx":
            logits = self._sess.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0][0].astype(np.float32)
        else:
            import torch

            tin = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self._model(**tin).logits[0].float().cpu().numpy()

        hyp_indices = [i for i, sid in enumerate(seq_ids) if sid == 1 and offsets[i][1] > offsets[i][0]]
        if not hyp_indices:
            return GroundednessResult(1.0, 0.0, 0.0, [])

        z_all = logits[:, 1] - logits[:, 0]
        p_all = 1.0 / (1.0 + np.exp(-np.clip(z_all, -40.0, 40.0)))
        p_consistent, p_peak = topk_lme_score(z_all[hyp_indices], k=6, beta=2.0)
        spans = merge_hallucinated_spans(response, hyp_indices, offsets, p_all, threshold=threshold)
        return GroundednessResult(
            consistent_score=round(p_consistent, 4),
            hallucinated_score=round(1.0 - p_consistent, 4),
            peak_token_hal_prob=round(p_peak, 4),
            hallucinated_spans=spans,
        )
