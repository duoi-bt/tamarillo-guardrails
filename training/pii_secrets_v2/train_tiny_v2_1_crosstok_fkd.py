"""Cross-Tokenizer Ensemble Token-Level Logit + Penultimate Feature-KD Trainer (v2.1)
for Tamarillo/pii-secrets-guard-tiny-en (32.0M Ettin-encoder-32m).

Upgrades over v2 (which trained tiny-en with ZERO teacher distillation):
  1. Cross-Tokenizer Exact Character-Midpoint Span Alignment (`CrossTokSpanKD`):
       Slices each student window's exact character span `[c_min, c_max]`, tokenizes it with the
       shared `mmBERT` tokenizer (`Tamarillo/pii-secrets-guard-base` + `small`), and maps every
       non-special student subword `s` via midpoint `(cs + ce) // 2` to its exact teacher token
       index `t_map[s]` — enabling vectorized GPU `torch.gather` with zero disk cache bloat!
  2. Dual-Teacher Frozen bf16 Ensemble (`<0.95 GB` VRAM):
       - `0.55 * Tamarillo/pii-secrets-guard-base` (308M, 768-d penultimate, 0.789 YalenLabs OOD, 0.2% HN FPR)
       - `0.45 * Tamarillo/pii-secrets-guard-small` (141M, 384-d penultimate, 0.914 Agent-PII OOD, 0.983 Secrets)
       Captures BOTH 43-class ensemble soft logits AND post-head penultimate representations via
       explicit `return None` forward pre-hooks on `.classifier`.
  3. Entity-Aware Importance-Weighted Per-Token KD + Penultimate Feature-KD:
       - Upweights tokens where gold `label > 0` OR teacher `P(non-O) > 0.15` by `2.5x` (and
         hard-negative docs by `1.65x`), focusing distillation capacity on entity boundaries and
         dark-knowledge false-positive traps rather than easy background `O` tokens.
       - Combines Partial-Label Marginalized NER Loss (`0.35`) + Entity-Weighted Soft-Logit KL/Z-MSE (`0.40`)
         + Dual-Projection Penultimate Feature-KD (`0.25`, discarded at inference -> 0 overhead!).
  4. Token-Capped Dynamic Length-Bucketed Batching (`max_tokens=16384`) + EMA (`0.996`) + strict
     validation-only checkpoint selection (`0.60 * micro_f1 + 0.35 * macro_f1 - 0.10 * hn_doc_fpr`).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from seqeval.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from taxonomy import BIO_LABELS, CANONICAL_ENTITIES, ID2LABEL, LABEL2ID
from train import align_char_spans_to_bio, load_jsonl
from train_v2 import ModelEMA, _build_o_union_mask

NUM_LABELS = len(BIO_LABELS)


class ListDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


class TokenBudgetLengthBucketSampler:
    """Length-bucketed sampler that caps batch size at both `max_batch_size` and `max_tokens`."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        max_batch_size: int = 32,
        max_tokens: int = 16384,
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        self.items = items
        self.max_batch_size = max_batch_size
        self.max_tokens = max_tokens
        self.seed = seed
        self.shuffle = shuffle
        self._batches = self._build(seed)

    def _build(self, seed: int) -> list[list[int]]:
        rng = random.Random(seed)
        if self.shuffle:
            order = sorted(
                range(len(self.items)),
                key=lambda i: max(len(self.items[i]["input_ids"]), len(self.items[i].get("t_input_ids", ()))) + rng.randint(-16, 16),
            )
        else:
            order = sorted(range(len(self.items)), key=lambda i: len(self.items[i]["input_ids"]))

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max_l = 0
        for idx in order:
            it = self.items[idx]
            l_eff = max(len(it["input_ids"]), len(it.get("t_input_ids", ())))
            new_max = max(cur_max_l, l_eff)
            if cur and (len(cur) >= self.max_batch_size or new_max * (len(cur) + 1) > self.max_tokens):
                batches.append(cur)
                cur = [idx]
                cur_max_l = l_eff
            else:
                cur.append(idx)
                cur_max_l = new_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, ep: int) -> None:
        self._batches = self._build(self.seed + 1009 * (ep + 1))

    def __iter__(self):
        yield from self._batches

    def __len__(self) -> int:
        return len(self._batches)


def _align_student_to_teacher_tokens(
    s_offsets: list[tuple[int, int]],
    s_specs: list[int],
    c_min: int,
    t_offsets: list[tuple[int, int]],
    t_specs: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """O(L_s + L_t) midpoint alignment from student subwords to teacher subword indices."""
    ls = len(s_offsets)
    t_map = np.zeros(ls, dtype=np.int16)
    t_valid = np.zeros(ls, dtype=np.uint8)

    t_spans: list[tuple[int, int, int]] = []
    for ti, ((ts, te), tsp) in enumerate(zip(t_offsets, t_specs)):
        if tsp == 0 and te > ts:
            t_spans.append((ts, te, ti))
    if not t_spans:
        return t_map, t_valid

    nt = len(t_spans)
    ptr = 0
    for si, ((cs, ce), ssp) in enumerate(zip(s_offsets, s_specs)):
        if ssp == 1 or ce <= cs:
            continue
        mid = ((cs - c_min) + (ce - c_min)) // 2
        # CRITICAL: Never map student tokens past truncated teacher text to the final teacher token!
        if mid >= t_spans[-1][1]:
            continue
        while ptr + 1 < nt and t_spans[ptr][1] <= mid:
            ptr += 1
        # Choose between ptr and ptr-1 if mid fell in whitespace between them
        best_ti = t_spans[ptr][2]
        if ptr > 0 and mid < t_spans[ptr][0]:
            d_prev = mid - t_spans[ptr - 1][1]
            d_curr = t_spans[ptr][0] - mid
            if d_prev <= d_curr:
                best_ti = t_spans[ptr - 1][2]
        t_map[si] = best_ti
        t_valid[si] = 1
    return t_map, t_valid


def tokenize_rows_crosstok(
    rows: list[dict[str, Any]],
    s_tok: Any,
    t_tok: Any | None,
    max_length: int,
    stride: int = 128,
    chunk_size: int = 3000,
) -> list[dict[str, Any]]:
    """Tokenize rows for student and (if t_tok provided) exact char-aligned teacher windows."""
    items: list[dict[str, Any]] = []
    mask_cache: dict[tuple[str, ...], np.ndarray] = {}
    # mmBERT produces ~1.3x more tokens on EN logs than Ettin; allow 3072 so 2048-tok windows never truncate!
    t_max_len = min(max(max_length + 1024, 3072), 4096)

    for st in range(0, len(rows), chunk_size):
        chunk = rows[st : st + chunk_size]
        texts = [r["text"] for r in chunk]
        enc = s_tok(
            texts,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_token_type_ids=False,
        )
        smap = enc["overflow_to_sample_mapping"]
        offs = enc["offset_mapping"]
        specs = enc["special_tokens_mask"]
        s_ids_all = enc["input_ids"]

        win_texts: list[str] = []
        win_cmins: list[int] = []
        if t_tok is not None:
            for i, orig_i in enumerate(smap):
                txt = texts[orig_i]
                c_min = len(txt)
                c_max = 0
                for (cs, ce), sp in zip(offs[i], specs[i]):
                    if sp == 0 and ce > cs:
                        if cs < c_min:
                            c_min = cs
                        if ce > c_max:
                            c_max = ce
                if c_max > c_min:
                    win_texts.append(txt[c_min:c_max])
                    win_cmins.append(c_min)
                else:
                    win_texts.append("")
                    win_cmins.append(0)
            t_enc = t_tok(
                win_texts,
                truncation=True,
                max_length=t_max_len,
                return_offsets_mapping=True,
                return_special_tokens_mask=True,
                return_token_type_ids=False,
            )
            t_ids_all = t_enc["input_ids"]
            t_offs_all = t_enc["offset_mapping"]
            t_specs_all = t_enc["special_tokens_mask"]
        else:
            t_ids_all = t_offs_all = t_specs_all = None

        for i, orig_i in enumerate(smap):
            r = chunk[orig_i]
            lbls = align_char_spans_to_bio(r["text"], r.get("spans", []), offs[i], specs[i])
            ann = r.get("annotated_entities")
            key = tuple(sorted(ann)) if ann is not None else ("__ALL__",)
            if key not in mask_cache:
                mask_cache[key] = np.array(_build_o_union_mask(ann), dtype=np.bool_)

            rec: dict[str, Any] = {
                "input_ids": np.asarray(s_ids_all[i], dtype=np.int32),
                "labels": np.asarray(lbls, dtype=np.int16),
                "o_mask": mask_cache[key],
                "is_hn": 1 if r.get("category") == "hard_negative" else 0,
            }
            if t_tok is not None:
                t_map, t_valid = _align_student_to_teacher_tokens(
                    offs[i], specs[i], win_cmins[i], t_offs_all[i], t_specs_all[i]
                )
                rec["t_input_ids"] = np.asarray(t_ids_all[i], dtype=np.int32)
                rec["t_map"] = t_map
                rec["t_valid"] = t_valid
            items.append(rec)

        del enc, smap, offs, specs, s_ids_all
        if t_tok is not None:
            del t_enc, t_ids_all, t_offs_all, t_specs_all, win_texts, win_cmins

    return items


def make_collate_crosstok(s_pad_id: int, t_pad_id: int | None = None):
    def _fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        bs = len(batch)
        ml_s = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        ids = torch.full((bs, ml_s), s_pad_id, dtype=torch.long)
        am = torch.zeros((bs, ml_s), dtype=torch.long)
        lbls = torch.full((bs, ml_s), -100, dtype=torch.long)
        o_masks = torch.zeros((bs, NUM_LABELS), dtype=torch.bool)
        is_hn = torch.zeros(bs, dtype=torch.bool)

        has_t = t_pad_id is not None and "t_input_ids" in batch[0]
        if has_t:
            ml_t = ((max(len(x["t_input_ids"]) for x in batch) + 7) // 8) * 8
            t_ids = torch.full((bs, ml_t), int(t_pad_id), dtype=torch.long)
            t_am = torch.zeros((bs, ml_t), dtype=torch.long)
            t_map = torch.zeros((bs, ml_s), dtype=torch.long)
            t_valid = torch.zeros((bs, ml_s), dtype=torch.bool)

        for i, x in enumerate(batch):
            ls = len(x["input_ids"])
            ids[i, :ls] = torch.from_numpy(x["input_ids"].astype(np.int64, copy=False))
            am[i, :ls] = 1
            lbls[i, :ls] = torch.from_numpy(x["labels"].astype(np.int64, copy=False))
            o_masks[i] = torch.from_numpy(x["o_mask"])
            is_hn[i] = bool(x["is_hn"])
            if has_t:
                lt = len(x["t_input_ids"])
                t_ids[i, :lt] = torch.from_numpy(x["t_input_ids"].astype(np.int64, copy=False))
                t_am[i, :lt] = 1
                t_map[i, :ls] = torch.from_numpy(x["t_map"].astype(np.int64, copy=False))
                t_valid[i, :ls] = torch.from_numpy(x["t_valid"].astype(np.bool_, copy=False))

        out = {
            "input_ids": ids,
            "attention_mask": am,
            "labels": lbls,
            "o_masks": o_masks,
            "is_hn": is_hn,
        }
        if has_t:
            out["t_input_ids"] = t_ids
            out["t_attention_mask"] = t_am
            out["t_map"] = t_map
            out["t_valid"] = t_valid
        return out

    return _fn


class DualFeatureProjector(nn.Module):
    """Training-only token-level penultimate feature projectors (discarded before saving!)."""

    def __init__(self, s_dim: int = 384, t_base_dim: int = 768, t_small_dim: int = 384) -> None:
        super().__init__()
        self.proj_base = nn.Sequential(
            nn.Linear(s_dim, t_base_dim),
            nn.GELU(),
            nn.LayerNorm(t_base_dim),
            nn.Linear(t_base_dim, t_base_dim),
        )
        self.proj_small = nn.Sequential(
            nn.Linear(s_dim, t_small_dim),
            nn.GELU(),
            nn.LayerNorm(t_small_dim),
            nn.Linear(t_small_dim, t_small_dim),
        )


def compute_crosstok_fkd_loss(
    s_logits: torch.Tensor,
    s_hidden: torch.Tensor,
    labels: torch.Tensor,
    o_masks: torch.Tensor,
    is_hn: torch.Tensor,
    t_logits_aligned: torch.Tensor,
    t_h_base_aligned: torch.Tensor,
    t_h_small_aligned: torch.Tensor,
    t_valid: torch.Tensor,
    projector: DualFeatureProjector,
    hn_weight: float = 1.65,
    b_weight: float = 1.15,
    w_ner: float = 0.55,
    w_logit_kd: float = 0.30,
    w_feat_kd: float = 0.15,
    kd_temp: float = 2.0,
    ent_kd_boost: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Partial-Label NER + Entity-Weighted Cross-Tokenizer Logit KD + Dual Penultimate Feature-KD."""
    lg = s_logits.float()
    B, L, C = lg.shape
    valid = labels != -100
    if not valid.any():
        zero = lg.sum() * 0.0
        return zero, {"l_ner": 0.0, "l_kd": 0.0, "l_feat": 0.0}

    # --- 1. True Partial-Label Marginalized NER Loss ---
    log_Z = torch.logsumexp(lg, dim=-1)
    is_o = (labels == 0) & valid
    is_ent = (labels > 0) & valid

    loss_tok = torch.zeros((B, L), dtype=torch.float32, device=lg.device)
    if is_o.any():
        masked_lg = lg.masked_fill(~o_masks.unsqueeze(1), -1e9)
        log_num = torch.logsumexp(masked_lg, dim=-1)
        o_nll = (log_Z - log_num).clamp_min(0.0)
        w_o = torch.where(is_hn.unsqueeze(1), torch.full_like(o_nll, hn_weight), torch.ones_like(o_nll))
        loss_tok = torch.where(is_o, o_nll * w_o, loss_tok)

    if is_ent.any():
        safe_y = labels.clamp_min(0)
        log_p = lg - log_Z.unsqueeze(-1)
        nll_ent = -log_p.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
        smooth_ent = -log_p.mean(dim=-1)
        ent_loss = 0.98 * nll_ent + 0.02 * smooth_ent
        is_b = (labels > 0) & ((labels % 2) == 1)
        w_e = torch.where(is_b, torch.full_like(ent_loss, b_weight), torch.ones_like(ent_loss))
        loss_tok = torch.where(is_ent, ent_loss * w_e, loss_tok)

    l_ner = loss_tok[valid].mean()

    # --- 2. Cross-Tokenizer KD Mask (Exclude is_hn docs so hard negatives get 100% crisp gold O!) ---
    kd_mask = valid & t_valid & (~is_hn.unsqueeze(1))
    if not kd_mask.any():
        return l_ner, {"l_ner": float(l_ner.item()), "l_kd": 0.0, "l_feat": 0.0}

    t_lg = t_logits_aligned.float()
    with torch.no_grad():
        tok_w = torch.ones((B, L), dtype=torch.float32, device=lg.device)
        if ent_kd_boost > 1.0:
            t_prob_o = F.softmax(t_lg, dim=-1)[..., 0]
            hot_tok = is_ent | (t_prob_o < 0.85)
            tok_w = torch.where(hot_tok, torch.full_like(tok_w, ent_kd_boost), tok_w)
        # Hard-negative precision priority NEVER overwritten!
        tok_w = torch.where(is_hn.unsqueeze(1), torch.full_like(tok_w, hn_weight), tok_w)

    w_v = tok_w[kd_mask]  # (N,)
    w_norm = w_v / w_v.sum().clamp_min(1e-6)

    # --- 3. Weighted Per-Token Soft-Logit KL (T=2.0) + Z-score Logit MSE ---
    s_v = lg[kd_mask]  # (N, C)
    t_v = t_lg[kd_mask]
    p_t = F.softmax(t_v / kd_temp, dim=-1)
    log_p_s = F.log_softmax(s_v / kd_temp, dim=-1)
    kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (kd_temp ** 2)
    l_kl = (kl_tok * w_norm).sum()

    s_z = (s_v - s_v.mean(dim=-1, keepdim=True)) / (s_v.std(dim=-1, keepdim=True, unbiased=False) + 1e-5)
    t_z = (t_v - t_v.mean(dim=-1, keepdim=True)) / (t_v.std(dim=-1, keepdim=True, unbiased=False) + 1e-5)
    zmse_tok = (s_z - t_z).pow(2).mean(dim=-1)
    l_zmse = (zmse_tok * w_norm).sum()
    l_kd = 0.75 * l_kl + 0.25 * l_zmse

    # --- 4. Weighted Dual Penultimate Feature-KD (Base 768-d + Small 384-d) ---
    if w_feat_kd > 0.0:
        hs_v = s_hidden[kd_mask].float()  # (N, 384)
        hb_t = F.normalize(t_h_base_aligned[kd_mask].float(), dim=-1)
        hs_t = F.normalize(t_h_small_aligned[kd_mask].float(), dim=-1)

        pb_s = F.normalize(projector.proj_base(hs_v), dim=-1)
        ps_s = F.normalize(projector.proj_small(hs_v), dim=-1)

        cos_b = (1.0 - (pb_s * hb_t).sum(dim=-1))
        cos_s = (1.0 - (ps_s * hs_t).sum(dim=-1))
        l1_b = F.smooth_l1_loss(pb_s, hb_t, reduction="none").mean(dim=-1)
        l1_s = F.smooth_l1_loss(ps_s, hs_t, reduction="none").mean(dim=-1)

        feat_tok = 0.60 * (cos_b + 0.25 * l1_b) + 0.40 * (cos_s + 0.25 * l1_s)
        l_feat = (feat_tok * w_norm).sum()
    else:
        l_feat = torch.zeros((), device=lg.device)

    total = w_ner * l_ner + w_logit_kd * l_kd + w_feat_kd * l_feat
    return total, {
        "l_ner": float(l_ner.item()),
        "l_kd": float(l_kd.item()),
        "l_feat": float(l_feat.item()),
    }


@torch.no_grad()
def evaluate_ner(model: nn.Module, loader: DataLoader, device: str, use_bf16: bool) -> dict[str, float]:
    model.eval()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    true_seqs: list[list[str]] = []
    pred_seqs: list[list[str]] = []
    hn_docs = hn_fp_docs = hn_toks = hn_fp_toks = 0

    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        am = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=dtype) if device == "cuda" else contextlib.nullcontext():
            logits = model(input_ids=ids, attention_mask=am).logits
        preds = logits.argmax(dim=-1).cpu().numpy()
        lbls = batch["labels"].numpy()
        is_hns = batch["is_hn"].numpy()

        for p_row, l_row, is_h in zip(preds, lbls, is_hns):
            t_seq, p_seq = [], []
            doc_fp = False
            for p_id, l_id in zip(p_row, l_row):
                if l_id == -100:
                    continue
                t_lbl = ID2LABEL[int(l_id)]
                p_lbl = ID2LABEL[int(p_id)]
                t_seq.append(t_lbl)
                p_seq.append(p_lbl)
                if is_h:
                    hn_toks += 1
                    if p_lbl != "O":
                        hn_fp_toks += 1
                        doc_fp = True
            true_seqs.append(t_seq)
            pred_seqs.append(p_seq)
            if is_h:
                hn_docs += 1
                if doc_fp:
                    hn_fp_docs += 1

    micro_f1 = float(f1_score(true_seqs, pred_seqs, mode="strict", average="micro"))
    macro_f1 = float(f1_score(true_seqs, pred_seqs, mode="strict", average="macro"))
    prec = float(precision_score(true_seqs, pred_seqs, mode="strict", average="micro"))
    rec = float(recall_score(true_seqs, pred_seqs, mode="strict", average="micro"))
    hn_doc_fpr = hn_fp_docs / max(1, hn_docs) if hn_docs else 0.0
    hn_fpr_1k = 1000.0 * hn_fp_toks / max(1, hn_toks) if hn_toks else 0.0
    sel = 0.55 * micro_f1 + 0.35 * macro_f1 - 0.35 * hn_doc_fpr
    model.train()
    return {
        "micro_f1": round(micro_f1, 5),
        "macro_f1": round(macro_f1, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "hardneg_doc_fpr": round(hn_doc_fpr, 5),
        "hardneg_fpr_per_1k_tok": round(hn_fpr_1k, 4),
        "selection_score": round(sel, 5),
    }


def _attach_classifier_prehook(mod: nn.Module) -> tuple[list[torch.Tensor], Any]:
    """Attach safe explicit `return None` forward pre-hook on `.classifier`."""
    buf: list[torch.Tensor] = []

    def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        buf.clear()
        buf.append(inp[0])
        return None

    handle = mod.classifier.register_forward_pre_hook(_hook)
    return buf, handle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="jhu-clsp/ettin-encoder-32m")
    parser.add_argument("--init-from", type=str, default="", help="Optional trained checkpoint dir to warm-start from")
    parser.add_argument("--teacher-base", type=str, default="Tamarillo/pii-secrets-guard-base")
    parser.add_argument("--teacher-small", type=str, default="Tamarillo/pii-secrets-guard-small")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--hn-weight", type=float, default=2.25)
    parser.add_argument("--b-weight", type=float, default=1.15)
    parser.add_argument("--w-ner", type=float, default=0.55)
    parser.add_argument("--w-logit-kd", type=float, default=0.30)
    parser.add_argument("--w-feat-kd", type=float, default=0.15)
    parser.add_argument("--ent-kd-boost", type=float, default=1.0)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    init_src = args.init_from or args.base_model
    s_tok = AutoTokenizer.from_pretrained(init_src, use_fast=True)
    t_tok = AutoTokenizer.from_pretrained(args.teacher_base, use_fast=True)
    s_pad_id = s_tok.pad_token_id if s_tok.pad_token_id is not None else 0
    t_pad_id = t_tok.pad_token_id if t_tok.pad_token_id is not None else 0

    cfg = AutoConfig.from_pretrained(init_src, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    print(f"[crosstok_fkd] Initializing student weights from {init_src} ...", flush=True)
    model = AutoModelForTokenClassification.from_pretrained(
        init_src, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True
    )
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    print(f"[crosstok_fkd] Loading frozen bf16 ensemble teachers: {args.teacher_base} + {args.teacher_small} ...", flush=True)
    t_base = AutoModelForTokenClassification.from_pretrained(
        args.teacher_base, attn_implementation="eager", torch_dtype=amp_dtype
    )
    t_small = AutoModelForTokenClassification.from_pretrained(
        args.teacher_small, attn_implementation="eager", torch_dtype=amp_dtype
    )
    for tm in (t_base, t_small):
        if hasattr(tm.config, "reference_compile"):
            tm.config.reference_compile = False
        tm.to(device).eval()
        for p in tm.parameters():
            p.requires_grad_(False)

    s_h_dim = int(model.config.hidden_size)
    tb_h_dim = int(t_base.config.hidden_size)
    ts_h_dim = int(t_small.config.hidden_size)
    projector = DualFeatureProjector(s_dim=s_h_dim, t_base_dim=tb_h_dim, t_small_dim=ts_h_dim).to(device)

    s_buf, s_handle = _attach_classifier_prehook(model)
    tb_buf, tb_handle = _attach_classifier_prehook(t_base)
    ts_buf, ts_handle = _attach_classifier_prehook(t_small)

    print("[crosstok_fkd] Loading & cross-tokenizing datasets ...", flush=True)
    t_tok0 = time.time()
    train_raw = load_jsonl(data_dir / "train.jsonl")
    val_raw = load_jsonl(data_dir / "val.jsonl")
    train_items = tokenize_rows_crosstok(train_raw, s_tok, t_tok, max_length=args.max_length)
    val_items = tokenize_rows_crosstok(val_raw, s_tok, None, max_length=args.max_length)
    n_train, n_val = len(train_items), len(val_items)
    # Sanity check alignment rate
    align_rates = [float(it["t_valid"].mean()) for it in train_items[:1000] if len(it["t_valid"]) > 0]
    print(
        f"[crosstok_fkd] Tokenized in {time.time()-t_tok0:.1f}s: train_win={n_train:,}, val_win={n_val:,}, "
        f"mean_t_valid_frac={np.mean(align_rates):.3f}",
        flush=True,
    )
    del train_raw, val_raw
    gc.collect()

    tr_sampler = TokenBudgetLengthBucketSampler(
        train_items, max_batch_size=args.max_batch_size, max_tokens=args.max_tokens, seed=args.seed, shuffle=True
    )
    va_sampler = TokenBudgetLengthBucketSampler(
        val_items, max_batch_size=32, max_tokens=24576, seed=args.seed, shuffle=False
    )
    # num_workers=0 avoids /dev/shm 64MB cap and is sub-ms with pre-packed numpy arrays!
    tr_loader = DataLoader(
        ListDataset(train_items), batch_sampler=tr_sampler, collate_fn=make_collate_crosstok(s_pad_id, t_pad_id), num_workers=0, pin_memory=True
    )
    va_loader = DataLoader(
        ListDataset(val_items), batch_sampler=va_sampler, collate_fn=make_collate_crosstok(s_pad_id, None), num_workers=0, pin_memory=True
    )

    steps_per_ep = max(1, math.ceil(len(tr_loader) / args.grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = max(150, int(0.08 * total_steps))
    eval_every = max(350, min(steps_per_ep // 2, total_steps // 2))

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    proj_lr = args.lr * (4.0 if args.init_from else 1.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.0},
            {"params": [p for n, p in projector.named_parameters() if not any(nd in n for nd in no_decay)], "lr": proj_lr, "weight_decay": 0.01},
            {"params": [p for n, p in projector.named_parameters() if any(nd in n for nd in no_decay)], "lr": proj_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    ema: ModelEMA | None = None

    print(
        f"[crosstok_fkd] START {args.base_model} (s={s_h_dim}d <- base={tb_h_dim}d + small={ts_h_dim}d): "
        f"batches/ep={len(tr_loader):,}, steps={total_steps:,}, lr={args.lr}, weights=({args.w_ner},{args.w_logit_kd},{args.w_feat_kd})",
        flush=True,
    )
    t0 = time.time()
    global_step = 0
    best_score = -1e9
    best_metrics: dict[str, Any] = {}
    val_history: list[dict[str, Any]] = []
    running = defaultdict(float)
    running_n = 0
    model.train()
    projector.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(int(math.ceil(args.epochs))):
        tr_sampler.set_epoch(ep)
        accum = 0
        for step_idx, batch in enumerate(tr_loader):
            if global_step >= total_steps:
                break
            ids = batch["input_ids"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            lbls = batch["labels"].to(device, non_blocking=True)
            om = batch["o_masks"].to(device, non_blocking=True)
            hn = batch["is_hn"].to(device, non_blocking=True)
            t_ids = batch["t_input_ids"].to(device, non_blocking=True)
            t_am = batch["t_attention_mask"].to(device, non_blocking=True)
            t_map = batch["t_map"].to(device, non_blocking=True)
            t_valid = batch["t_valid"].to(device, non_blocking=True)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                    t_lg_b = t_base(input_ids=t_ids, attention_mask=t_am).logits
                    t_lg_s = t_small(input_ids=t_ids, attention_mask=t_am).logits
                    t_lg_ens = 0.55 * t_lg_b.float() + 0.45 * t_lg_s.float()
                    h_tb = tb_buf[0]
                    h_ts = ts_buf[0]
                # Vectorized cross-tokenizer gather onto student sequence positions!
                t_lg_al = torch.gather(t_lg_ens, 1, t_map.unsqueeze(-1).expand(-1, -1, NUM_LABELS))
                h_tb_al = torch.gather(h_tb, 1, t_map.unsqueeze(-1).expand(-1, -1, tb_h_dim))
                h_ts_al = torch.gather(h_ts, 1, t_map.unsqueeze(-1).expand(-1, -1, ts_h_dim))

            with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                s_logits = model(input_ids=ids, attention_mask=am).logits
                s_hidden = s_buf[0]

            eff_feat_w = args.w_feat_kd * (min(1.0, global_step / max(1, warmup_steps)) if args.init_from else 1.0)
            loss, st = compute_crosstok_fkd_loss(
                s_logits=s_logits,
                s_hidden=s_hidden,
                labels=lbls,
                o_masks=om,
                is_hn=hn,
                t_logits_aligned=t_lg_al,
                t_h_base_aligned=h_tb_al,
                t_h_small_aligned=h_ts_al,
                t_valid=t_valid,
                projector=projector,
                hn_weight=args.hn_weight,
                b_weight=args.b_weight,
                w_ner=args.w_ner,
                w_logit_kd=args.w_logit_kd,
                w_feat_kd=eff_feat_w,
                ent_kd_boost=args.ent_kd_boost,
            )

            if not torch.isfinite(loss):
                print(f"[warn] Non-finite loss at step={global_step}, skipping microbatch!", flush=True)
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                continue

            running["loss"] += float(loss.item())
            running["l_ner"] += st["l_ner"]
            running["l_kd"] += st["l_kd"]
            running["l_feat"] += st["l_feat"]
            running_n += 1

            (loss / args.grad_accum).backward()
            accum += 1
            if accum == args.grad_accum or (step_idx + 1 == len(tr_loader)):
                gnorm = float(
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()) + list(projector.parameters()), 1.0
                    ).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

                if global_step == warmup_steps:
                    ema = ModelEMA(model, decay=0.996)
                elif ema is not None:
                    ema.update(model)

                if global_step % 250 == 0 or global_step == 10:
                    avg = {k: round(v / max(1, running_n), 4) for k, v in running.items()}
                    print(
                        f"[{global_step:5d}/{total_steps}] lr={scheduler.get_last_lr()[0]:.2e} gnorm={gnorm:.2f} "
                        f"elapsed={time.time()-t0:.0f}s {avg}",
                        flush=True,
                    )
                    running.clear()
                    running_n = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    for tag, swap in (("raw", False), ("ema", True)):
                        if swap and ema is None:
                            continue
                        bak = ema.swap_in(model) if swap else None
                        vm = evaluate_ner(model, va_loader, device, use_bf16)
                        vm["step"] = global_step
                        vm["weights"] = tag
                        val_history.append(vm)
                        print(f"[val {tag.upper()} @ {global_step}] {json.dumps(vm)}", flush=True)
                        if vm["selection_score"] > best_score:
                            best_score = vm["selection_score"]
                            best_metrics = dict(vm)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            s_tok.save_pretrained(str(out_dir))
                            print(f"[ckpt] New best {tag.upper()} selection_score={best_score:.5f} saved!", flush=True)
                        if bak is not None:
                            ema.restore(model, bak)

    s_handle.remove()
    tb_handle.remove()
    ts_handle.remove()

    summary = {
        "version": "v2.1",
        "method": "crosstok_ensemble_logit_and_dual_penultimate_feature_kd_ema",
        "base_model": args.base_model,
        "teachers": [args.teacher_base, args.teacher_small],
        "teacher_weights": [0.55, 0.45],
        "loss_weights": {"ner": args.w_ner, "logit_kd": args.w_logit_kd, "feat_kd": args.w_feat_kd},
        "max_length": args.max_length,
        "hn_weight": args.hn_weight,
        "b_weight": args.b_weight,
        "train_windows": n_train,
        "val_windows": n_val,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[crosstok_fkd] DONE!", json.dumps(best_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
