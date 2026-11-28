"""
Apache-2.0 Surgical Prompt Injection Span Sanitizer (PyTorch & Zero-PyTorch ONNX).

Supports `Tamarillo/injection-span-guard-{tiny-en,small,base}` (v2 `small`/`base`, v1 `tiny-en`).
Uses native Top-4 Log-Mean-Exp (beta=2.0) document scoring and contiguous BIO span merging
to surgically redact injected instructions while preserving surrounding benign RAG/tool context.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np


@dataclass
class InjectionSpan:
    start: int
    end: int
    text: str
    max_prob: float


@dataclass
class SanitizeResult:
    doc_score: float
    is_injection: bool
    spans: List[InjectionSpan]
    sanitized: str


def topk_lme_score(logits: np.ndarray, k: int = 4, beta: float = 2.0) -> float:
    """Compute sigmoid(Top-k Log-Mean-Exp(beta)) document injection probability."""
    if logits.size == 0:
        return 0.0
    top = np.sort(logits.astype(np.float64))[::-1][:k]
    scaled = beta * top
    mx = float(np.max(scaled))
    lme = (mx + float(np.log(np.mean(np.exp(scaled - mx))))) / beta
    return float(1.0 / (1.0 + np.exp(-np.clip(lme, -40.0, 40.0))))


def extract_injection_spans(
    text: str,
    offsets: List[Tuple[int, int]],
    token_logits: np.ndarray,
    threshold: float = 0.50,
    merge_gap: int = 8,
    redaction_marker: str = "[REDACTED_INJECTION]",
) -> SanitizeResult:
    """Decode [T, 3] (O, B-INJECTION, I-INJECTION) logits into merged spans and sanitized text."""
    m12 = np.maximum(token_logits[:, 1], token_logits[:, 2])
    z_inj = m12 + np.log(np.exp(token_logits[:, 1] - m12) + np.exp(token_logits[:, 2] - m12)) - token_logits[:, 0]
    p_inj = 1.0 / (1.0 + np.exp(-np.clip(z_inj, -40.0, 40.0)))

    valid_z = [float(z_inj[i]) for i, (s, e) in enumerate(offsets) if e > s]
    doc_score = topk_lme_score(np.asarray(valid_z, dtype=np.float32), k=4, beta=2.0)

    merged: List[List[Any]] = []
    for (s, e), p in zip(offsets, p_inj):
        if e <= s or float(p) < threshold:
            continue
        if merged and s <= merged[-1][1] + merge_gap:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2] = max(merged[-1][2], float(p))
        else:
            merged.append([int(s), int(e), float(p)])

    spans = [InjectionSpan(start=s, end=e, text=text[s:e], max_prob=round(p, 4)) for s, e, p in merged]
    out, cur = [], 0
    for sp in spans:
        out.append(text[cur : sp.start] + redaction_marker)
        cur = sp.end
    out.append(text[cur:])
    return SanitizeResult(
        doc_score=round(doc_score, 4),
        is_injection=(doc_score >= threshold or len(spans) > 0),
        spans=spans,
        sanitized="".join(out),
    )


class InjectionSpanGuard:
    """Zero-PyTorch ONNX or PyTorch wrapper for Tamarillo/injection-span-guard."""

    def __init__(
        self,
        model_id: str = "Tamarillo/injection-span-guard-small",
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
            from transformers import AutoModelForTokenClassification

            self.model = AutoModelForTokenClassification.from_pretrained(
                model_id, attn_implementation="eager"
            ).eval()
            self.session = None
        else:
            raise ValueError(f"Unsupported backend: {backend!r} (expected 'onnx' or 'pytorch')")

    def sanitize(
        self,
        text: str,
        threshold: float = 0.50,
        merge_gap: int = 8,
        redaction_marker: str = "[REDACTED_INJECTION]",
    ) -> SanitizeResult:
        if not text or not text.strip():
            return SanitizeResult(doc_score=0.0, is_injection=False, spans=[], sanitized=text)

        enc = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            return_tensors="np" if self.backend == "onnx" else "pt",
        )
        offsets = enc.pop("offset_mapping")[0].tolist()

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

        return extract_injection_spans(
            text=text,
            offsets=[(int(s), int(e)) for s, e in offsets],
            token_logits=logits,
            threshold=threshold,
            merge_gap=merge_gap,
            redaction_marker=redaction_marker,
        )
