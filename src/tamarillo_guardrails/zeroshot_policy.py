"""Apache-2.0 Zero-Shot Policy NLI Guard Adapter (PyTorch & Zero-PyTorch ONNX).

Drop-in replacement for `MoritzLaurer/bge-m3-zeroshot-v2.0-c` using
`Tamarillo/zeroshot-policy-guard-{tiny-en,small,base}` v2 (0: entailment, 1: not_entailment).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PolicyScore:
    label: str
    score: float


@dataclass
class ZeroShotPolicyResult:
    top_label: str
    top_score: float
    scores: list[PolicyScore]


def decode_nli_entailment(logits: np.ndarray, entailment_idx: int = 0) -> float:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected >=2 NLI logits, got shape {logits.shape}")
    shifted = arr - float(np.max(arr))
    ex = np.exp(shifted)
    probs = ex / float(np.sum(ex))
    return float(probs[entailment_idx])


class ZeroShotPolicyGuard:
    """Zero-PyTorch ONNX or PyTorch zero-shot custom policy classifier."""

    def __init__(
        self,
        model_id: str = "Tamarillo/zeroshot-policy-guard-small",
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

    def classify(
        self,
        text: str,
        candidate_labels: list[str],
        hypothesis_template: str = "This example is {}.",
        multi_label: bool = False,
    ) -> ZeroShotPolicyResult:
        if not candidate_labels:
            raise ValueError("candidate_labels must be non-empty")
        hyps = [hypothesis_template.format(lbl) for lbl in candidate_labels]
        enc = self.tokenizer(
            [text] * len(hyps),
            hyps,
            padding=True,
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
            )[0]
        else:
            import torch

            with torch.no_grad():
                logits = self.model(**enc).logits.float().numpy()

        raw_scores = np.array([decode_nli_entailment(row, entailment_idx=0) for row in logits], dtype=np.float64)
        if not multi_label and len(raw_scores) > 1:
            # Softmax over entailment logits (matching HF zero-shot-classification pipeline)
            ent_logits = np.asarray(logits[:, 0], dtype=np.float64)
            sh = ent_logits - float(np.max(ent_logits))
            ex = np.exp(sh)
            final_scores = ex / float(np.sum(ex))
        else:
            final_scores = raw_scores

        ranked = sorted(
            [PolicyScore(label=lbl, score=round(float(sc), 4)) for lbl, sc in zip(candidate_labels, final_scores)],
            key=lambda x: x.score,
            reverse=True,
        )
        return ZeroShotPolicyResult(top_label=ranked[0].label, top_score=ranked[0].score, scores=ranked)
