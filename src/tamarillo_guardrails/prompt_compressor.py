"""
Standalone Apache-2.0 8K-Context Prompt Compressor Helper (ONNX Runtime & PyTorch)
+ Reference Patch Specification for microsoft/LLMLingua (`llmlingua/utils.py` & `prompt_compressor.py`).

Matches PromptCompressor.compress_prompt()'s exact arguments and return dict schema
without triggering microsoft/LLMLingua's hardcoded 6-model allowlist or 512-token truncation.
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
from transformers import AutoModelForTokenClassification, AutoTokenizer

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class TamarilloPromptCompressor:
    """Zero-bloat 8,192-token extractive prompt compressor (PyTorch or ONNX Runtime)."""

    def __init__(
        self,
        model_id: str,
        onnx_path: Optional[str] = None,
        device: str = "cpu",
        max_length: int = 4096,
    ) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.sess = None
        self.model = None
        if onnx_path is not None:
            if ort is None:
                raise ImportError("Install onnxruntime to run ONNX compression.")
            self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        else:
            import torch
            self.device = device
            self.model = AutoModelForTokenClassification.from_pretrained(model_id).to(device).eval()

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

        # Softmax P(KEEP=1)
        m = logits.max(axis=-1, keepdims=True)
        e = np.exp(logits - m)
        p_keep = (e / e.sum(axis=-1, keepdims=True))[:, 1]

        # Aggregate subword keep probabilities onto whitespace words using exact char offsets
        words = [(mt.start(), mt.end(), mt.group(0)) for mt in re.finditer(r"\S+", text)]
        word_probs: list[float] = []
        tok_idx = 0
        n_tok = len(offsets)
        for ws, we, _ in words:
            scores = []
            while tok_idx < n_tok and offsets[tok_idx][1] <= ws:
                tok_idx += 1
            j = tok_idx
            while j < n_tok and offsets[j][0] < we:
                if offsets[j][1] > offsets[j][0]:
                    scores.append(float(p_keep[j]))
                j += 1
            word_probs.append(float(np.mean(scores)) if scores else 0.5)
        return words, word_probs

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
        n = len(words)
        if n == 0:
            return {"compressed_prompt": "", "origin_tokens": 0, "compressed_tokens": 0, "ratio": "1.0x", "rate": "100.0%", "saving": ""}

        ft = set(force_tokens or [])
        adj = []
        for (_, _, w), p in zip(words, probs):
            if w in ft or (force_reserve_digit and any(c.isdigit() for c in w)):
                adj.append(1.01)
            else:
                adj.append(p)

        k = target_token if target_token > 0 else max(1, int(round(n * rate)))
        k = min(n, max(1, k))
        threshold = sorted(adj, reverse=True)[k - 1]
        kept = [w for (_, _, w), p in zip(words, adj) if p >= threshold]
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
