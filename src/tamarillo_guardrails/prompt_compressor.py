"""
Standalone Apache-2.0 8K-Context Prompt Compressor Helper (ONNX Runtime & PyTorch).

Matches LLMLingua's PromptCompressor.compress_prompt() arguments and return dict schema
without triggering microsoft/LLMLingua's hardcoded 6-model allowlist or 512-token truncation.
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


UNIT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]|[^\s\u4e00-\u9fff\u3040-\u30ff]+")


def aggregate_word_scores(
    text: str,
    offsets: list[list[int]] | list[tuple[int, int]],
    token_probs: np.ndarray,
) -> tuple[list[tuple[int, int, str]], list[float]]:
    """Aggregate subword KEEP probabilities onto CJK-aware word units using exact character offsets."""
    words = [(mt.start(), mt.end(), mt.group(0)) for mt in UNIT_RE.finditer(text)]
    word_probs: list[float] = []
    tok_idx = 0
    n_tok = len(offsets)
    for ws, we, _ in words:
        scores: list[float] = []
        while tok_idx < n_tok and offsets[tok_idx][1] <= ws:
            tok_idx += 1
        j = tok_idx
        while j < n_tok and offsets[j][0] < we:
            if offsets[j][1] > offsets[j][0]:
                scores.append(float(token_probs[j]))
            j += 1
        word_probs.append(float(np.mean(scores)) if scores else 0.5)
    return words, word_probs


def select_compressed_words(
    words: list[tuple[int, int, str]],
    probs: list[float],
    rate: float = 0.5,
    target_token: int = -1,
    force_tokens: Optional[list[str]] = None,
    force_reserve_digit: bool = False,
) -> dict[str, Any]:
    """Select top-k words by KEEP probability while preserving original word order."""
    n = len(words)
    if n == 0:
        return {
            "compressed_prompt": "",
            "origin_tokens": 0,
            "compressed_tokens": 0,
            "ratio": "1.0x",
            "rate": "100.0%",
            "saving": "",
        }

    ft = set(force_tokens or [])
    adj: list[float] = []
    for (_, _, w), p in zip(words, probs):
        if w in ft or (force_reserve_digit and any(c.isdigit() for c in w)):
            adj.append(1.01)
        else:
            adj.append(float(p))

    k = target_token if target_token > 0 else max(1, int(round(n * rate)))
    k = min(n, max(1, k))
    threshold = sorted(adj, reverse=True)[k - 1]
    kept = [w for (_, _, w), p in zip(words, adj) if p >= threshold][:k]
    out_text = " ".join(kept)
    ratio = n / max(len(kept), 1)
    return {
        "compressed_prompt": out_text,
        "origin_tokens": n,
        "compressed_tokens": len(kept),
        "ratio": f"{ratio:.1f}x",
        "rate": f"{100.0 * len(kept) / n:.1f}%",
        "saving": f"Saved {n - len(kept)} words ({100.0 * (1 - len(kept) / n):.1f}%)",
    }


class TamarilloPromptCompressor:
    """Zero-bloat 8K-token extractive prompt compressor (PyTorch or zero-PyTorch ONNX Runtime)."""

    def __init__(
        self,
        model_id: str = "Tamarillo/prompt-compressor-tiny-en",
        onnx_path: Optional[str] = None,
        onnx_filename: Optional[str] = None,
        device: str = "cpu",
        max_length: int = 4096,
        num_threads: int = 4,
    ) -> None:
        from transformers import AutoTokenizer

        self.model_id = model_id
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.sess = None
        self.model = None

        if onnx_path is None and onnx_filename is not None:
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(model_id, onnx_filename)

        if onnx_path is not None:
            if ort is None:
                raise ImportError("Install onnxruntime to run ONNX compression.")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        else:
            import torch
            from transformers import AutoConfig, AutoModelForTokenClassification

            self.device = device
            cfg = AutoConfig.from_pretrained(model_id)
            if hasattr(cfg, "reference_compile"):
                cfg.reference_compile = False
            kw = {"attn_implementation": "eager"} if getattr(cfg, "model_type", "") == "modernbert" else {}
            self.model = AutoModelForTokenClassification.from_pretrained(model_id, config=cfg, **kw).to(device).eval()

    def _keep_probs(self, text: str) -> tuple[list[tuple[int, int, str]], list[float]]:
        enc = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            return_tensors="np" if self.sess is not None else "pt",
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        if self.sess is not None:
            in_names = {i.name for i in self.sess.get_inputs()}
            inp = {k: enc[k].astype(np.int64) for k in enc if k in in_names}
            logits = self.sess.run(None, inp)[0][0]
        else:
            import torch

            tin = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                logits = self.model(**tin).logits[0].float().cpu().numpy()

        z = np.clip(logits[:, 1] - logits[:, 0], -40.0, 40.0)
        p_keep = 1.0 / (1.0 + np.exp(-z))
        return aggregate_word_scores(text, offsets, p_keep)

    def compress_prompt(
        self,
        context: str | list[str],
        rate: float = 0.5,
        target_token: int = -1,
        force_tokens: Optional[list[str]] = None,
        force_reserve_digit: bool = False,
    ) -> dict[str, Any]:
        text = "\n\n".join(context) if isinstance(context, list) else str(context)
        words, probs = self._keep_probs(text)
        return select_compressed_words(
            words,
            probs,
            rate=rate,
            target_token=target_token,
            force_tokens=force_tokens,
            force_reserve_digit=force_reserve_digit,
        )
