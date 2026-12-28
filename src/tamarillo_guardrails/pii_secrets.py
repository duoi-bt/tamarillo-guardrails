"""Apache-2.0 Local PII & Developer Secrets Guard Adapter (PyTorch & Zero-PyTorch ONNX).

Supports `Tamarillo/pii-secrets-guard-{tiny-en,small,base}` (21 BIO entity types covering
PII + cloud/dev secrets: PERSON, EMAIL_ADDRESS, PHONE_NUMBER, SSN, CREDIT_CARD, IBAN_CODE,
API_KEY, AUTH_TOKEN, DATABASE_URI, PRIVATE_KEY, PASSWORD, IP_ADDRESS, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def default_pii_onnx_filename(model_id: str) -> str:
    """Return the fastest verified ONNX artifact for each pii-secrets-guard tier."""
    low = model_id.lower()
    if "tiny-en" in low:
        return "onnx/model.onnx"
    return "onnx/model_quantized.onnx"


@dataclass
class PIIEntity:
    entity_type: str
    start: int
    end: int
    text: str
    score: float


@dataclass
class PIIRedactResult:
    has_pii: bool
    entities: list[PIIEntity]
    redacted: str


def extract_pii_entities(
    text: str,
    offsets: Sequence[tuple[int, int]],
    token_logits: np.ndarray,
    id2label: Mapping[int, str],
    threshold: float = 0.50,
    merge_gap: int = 1,
    redact_format: str = "[REDACTED_{entity_type}]",
) -> PIIRedactResult:
    """Decode [T, C] BIO token logits into merged PII/Secret spans and surgically redacted text."""
    arr = np.asarray(token_logits, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return PIIRedactResult(has_pii=False, entities=[], redacted=text)

    shifted = arr - arr.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    pred_ids = probs.argmax(axis=-1)
    pred_scores = probs.max(axis=-1)

    merged: list[list[Any]] = []
    for (s, e), cid, sc in zip(offsets, pred_ids.tolist(), pred_scores.tolist()):
        if e <= s:
            continue
        lbl = id2label.get(int(cid), id2label.get(str(cid), "O"))  # type: ignore[arg-type]
        if lbl == "O" or float(sc) < threshold:
            continue
        prefix, _, etype = lbl.partition("-")
        if not etype:
            etype = lbl
        if (
            merged
            and merged[-1][0] == etype
            and (prefix == "I" or int(s) <= merged[-1][2] + merge_gap)
            and int(s) <= merged[-1][2] + max(merge_gap, 2)
        ):
            merged[-1][2] = max(merged[-1][2], int(e))
            merged[-1][3] = max(merged[-1][3], float(sc))
        else:
            merged.append([etype, int(s), int(e), float(sc)])

    entities: list[PIIEntity] = []
    for et, s, e, sc in merged:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            entities.append(PIIEntity(entity_type=et, start=s, end=e, text=text[s:e], score=round(sc, 4)))
    out: list[str] = []
    cur = 0
    for ent in entities:
        out.append(text[cur : ent.start] + redact_format.format(entity_type=ent.entity_type))
        cur = ent.end
    out.append(text[cur:])
    return PIIRedactResult(has_pii=bool(entities), entities=entities, redacted="".join(out))


class PIISecretsGuard:
    """Zero-PyTorch ONNX or PyTorch PII + Secrets NER & surgical redaction adapter."""

    def __init__(
        self,
        model_id: str = "Tamarillo/pii-secrets-guard-small",
        backend: str = "onnx",
        onnx_filename: str | None = None,
        max_length: int = 2048,
        threads: int = 4,
    ) -> None:
        from transformers import AutoConfig, AutoTokenizer

        self.model_id = model_id
        self.backend = backend
        self.onnx_filename = onnx_filename or default_pii_onnx_filename(model_id)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        cfg = AutoConfig.from_pretrained(model_id)
        raw_map = getattr(cfg, "id2label", None) or {}
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in raw_map.items()}

        if backend == "onnx":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(model_id, self.onnx_filename)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self._in_names = {i.name for i in self.session.get_inputs()}
            self.model = None
        elif backend == "pytorch":
            from transformers import AutoModelForTokenClassification

            self.model = AutoModelForTokenClassification.from_pretrained(
                model_id, attn_implementation="eager"
            ).eval()
            self.session = None
            self._in_names = set()
        else:
            raise ValueError(f"Unsupported backend: {backend!r} (expected 'onnx' or 'pytorch')")

    def redact(
        self,
        text: str,
        threshold: float = 0.50,
        merge_gap: int = 1,
        redact_format: str = "[REDACTED_{entity_type}]",
    ) -> PIIRedactResult:
        if not text or not text.strip():
            return PIIRedactResult(has_pii=False, entities=[], redacted=text)

        enc = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            return_tensors="np" if self.backend == "onnx" else "pt",
        )
        offsets = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]

        if self.backend == "onnx":
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self._in_names}
            logits = self.session.run(["logits"], feed)[0][0]
        else:
            import torch

            with torch.no_grad():
                logits = self.model(**enc).logits[0].float().numpy()

        return extract_pii_entities(
            text=text,
            offsets=offsets,
            token_logits=logits,
            id2label=self.id2label,
            threshold=threshold,
            merge_gap=merge_gap,
            redact_format=redact_format,
        )

    scan = redact
