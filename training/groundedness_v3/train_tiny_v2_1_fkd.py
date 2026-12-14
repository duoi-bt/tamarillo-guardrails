"""Cross-Tokenizer Dual-Teacher Penultimate Feature-KD + CORTEX-LS-SpanKD Trainer (v2.1)
for `Tamarillo/groundedness-guard-tiny-en` (32.0M `jhu-clsp/ettin-encoder-32m`).

Upgrades over v2 (`0.702` 3-OOD Mean AUC):
  1. Warm-starts directly from live `Tamarillo/groundedness-guard-tiny-en` v2 (already pretrained on
     112K Stage-1 NLI + Stage-2 CORTEX).
  2. Online Frozen bf16 Dual-Teacher Ensemble (`<0.95 GB` VRAM, shared `mmBERT` tokenizer):
       - `0.65 * Tamarillo/groundedness-guard-base` (307.5M, 768-d penultimate, 0.840 3-OOD / 0.808 SummEval / 0.930 FRANK)
       - `0.35 * Tamarillo/groundedness-guard-small` (140.6M, 384-d penultimate, 0.789 3-OOD / 0.902 RAGTruth)
  3. Exact Cross-Tokenizer Hypothesis-Token Midpoint Alignment (`t_map`, `t_valid`) with strict
     truncation headroom (`t_max_len=3584` vs `s_max_len=2560`) and boundary guard (`mid < t_spans[-1][1]`).
  4. Teacher-Consistency-Gated Dual Penultimate Feature-KD (`768-d` + `384-d` via discarded training-only
     MLP projectors -> 0 inference overhead!) + Temperature-Scaled Raw-Logit Token KD (`T=2.5`) +
     Z-Score Logit Alignment + O3PD Intra-Hypothesis Ranking + Soft-Dice Span-F1 + Bag-Level KL/MarginMSE.
  5. Integrates our new Apache-2.0 `Tamarillo/rag-hallucination-spans-2026` (`train` EN paired exact-span rows),
     strictly SHA-256 deduplicated against all val/test splits (`phi4_ood_test` 100% held out!).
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
import transformers.modeling_utils as _tmu
from torch.utils.data import DataLoader, Dataset

if getattr(_tmu, "ALL_PARALLEL_STYLES", None) is None:
    _tmu.ALL_PARALLEL_STYLES = {
        "colwise", "rowwise", "colwise_rep", "rowwise_rep",
        "sequence_parallel", "local_colwise", "local_rowwise", "local",
    }

from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from train_mg_cpil import (
    LengthBucketBatchSampler,
    ListDataset,
    _encode_dataset,
    _load_jsonl,
    _topk_lme_mil,
    make_collate_fn,
)
from train_r2_tok import TOK_ID2LABEL, TOK_LABEL2ID
from train_r3_tok import ModelEMA, compute_tok_mil_loss_v2
from train_tok import evaluate_tok_v2


class DualFeatureProjector(nn.Module):
    """Training-only token-level penultimate projectors (discarded before saving!)."""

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


def _attach_classifier_prehook(mod: nn.Module) -> tuple[list[torch.Tensor], Any]:
    """Explicit `return None` forward pre-hook capturing penultimate features before `.classifier`."""
    buf: list[torch.Tensor] = []

    def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        buf.clear()
        buf.append(inp[0])
        return None

    handle = mod.classifier.register_forward_pre_hook(_hook)
    return buf, handle


def _align_hyp_tokens(
    s_sids: list[int | None],
    s_offsets: list[tuple[int, int]],
    t_sids: list[int | None],
    t_offsets: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """O(L_s + L_t) midpoint char-span alignment strictly over hypothesis tokens (`sid == 1`)."""
    ls = len(s_offsets)
    t_map = np.zeros(ls, dtype=np.int16)
    t_valid = np.zeros(ls, dtype=np.uint8)

    t_spans: list[tuple[int, int, int]] = []
    for ti, (sid, (ts, te)) in enumerate(zip(t_sids, t_offsets)):
        if sid == 1 and te > ts:
            t_spans.append((ts, te, ti))
    if not t_spans:
        return t_map, t_valid

    nt = len(t_spans)
    t_max_char = t_spans[-1][1]
    ptr = 0
    for si, (sid, (cs, ce)) in enumerate(zip(s_sids, s_offsets)):
        if sid != 1 or ce <= cs:
            continue
        mid = (cs + ce) // 2
        if mid >= t_max_char:
            continue
        while ptr + 1 < nt and t_spans[ptr][1] <= mid:
            ptr += 1
        best_ti = t_spans[ptr][2]
        if ptr > 0 and mid < t_spans[ptr][0]:
            if (mid - t_spans[ptr - 1][1]) <= (t_spans[ptr][0] - mid):
                best_ti = t_spans[ptr - 1][2]
        t_map[si] = best_ti
        t_valid[si] = 1
    return t_map, t_valid


def encode_crosstok_rows(
    rows: list[dict[str, Any]],
    s_tok: Any,
    t_tok: Any,
    s_max_len: int = 2560,
    t_max_len: int = 3584,
) -> list[dict[str, Any]]:
    t0 = time.time()
    encoded: list[dict[str, Any]] = []
    gid_map: dict[str, int] = {}

    for i, r in enumerate(rows):
        prem = r["premise"]
        hyp = r["hypothesis"]
        lbl = int(r["label"])
        gid_s = str(r.get("group_id") or "")
        if gid_s and gid_s not in gid_map:
            gid_map[gid_s] = len(gid_map) + 1
        gid = gid_map[gid_s] if gid_s else 0

        try:
            s_enc = s_tok(
                prem, hyp, truncation="only_first", max_length=s_max_len,
                return_token_type_ids=False, return_offsets_mapping=True,
            )
        except Exception:
            s_enc = s_tok(
                prem, hyp, truncation="longest_first", max_length=s_max_len,
                return_token_type_ids=False, return_offsets_mapping=True,
            )

        try:
            t_enc = t_tok(
                prem, hyp, truncation="only_first", max_length=t_max_len,
                return_token_type_ids=False, return_offsets_mapping=True,
            )
        except Exception:
            t_enc = t_tok(
                prem, hyp, truncation="longest_first", max_length=t_max_len,
                return_token_type_ids=False, return_offsets_mapping=True,
            )

        s_ids = s_enc["input_ids"]
        s_sids = s_enc.sequence_ids()
        s_offs = s_enc["offset_mapping"]
        t_ids = t_enc["input_ids"]
        t_sids = t_enc.sequence_ids()
        t_offs = t_enc["offset_mapping"]

        s_hyp = [1 if sid == 1 else 0 for sid in s_sids]
        t_hyp = [1 if sid == 1 else 0 for sid in t_sids]

        has_span = bool(r.get("has_span", False))
        hal_spans = r.get("hal_spans") or []
        span_labels = [-100] * len(s_ids)
        if has_span:
            for idx, (sid, (cs, ce)) in enumerate(zip(s_sids, s_offs)):
                if sid != 1 or ce <= cs:
                    continue
                if lbl == 1:
                    span_labels[idx] = 0
                else:
                    span_labels[idx] = 1 if any(cs < he and ce > hs for hs, he in hal_spans) else 0
            if lbl == 0 and 1 not in span_labels:
                span_labels = [-100] * len(s_ids)

        t_map, t_valid = _align_hyp_tokens(s_sids, s_offs, t_sids, t_offs)

        encoded.append({
            "input_ids": np.asarray(s_ids, dtype=np.int32),
            "label": lbl,
            "group_id": gid,
            "length": max(len(s_ids), len(t_ids)),
            "s_len": len(s_ids),
            "hyp_mask": np.asarray(s_hyp, dtype=np.uint8),
            "span_labels": np.asarray(span_labels, dtype=np.int8),
            "t_input_ids": np.asarray(t_ids, dtype=np.int32),
            "t_hyp_mask": np.asarray(t_hyp, dtype=np.uint8),
            "t_map": t_map,
            "t_valid": t_valid,
        })

    align_cov = [
        float(it["t_valid"].sum() / max(1, it["hyp_mask"].sum()))
        for it in encoded[:1000]
        if it["hyp_mask"].sum() > 0
    ]
    print(
        f"[encode_crosstok] Encoded {len(encoded):,} rows in {time.time() - t0:.1f}s | "
        f"mean_hyp_align_cov={np.mean(align_cov):.4f}",
        flush=True,
    )
    return encoded


class PairedTokenBudgetSampler:
    """Groups paired `(group_id)` examples together when possible while capping batch tokens."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        max_batch_size: int = 24,
        max_tokens: int = 12288,
        seed: int = 42,
    ) -> None:
        self.items = items
        self.max_batch_size = max_batch_size
        self.max_tokens = max_tokens
        self.seed = seed
        self._batches = self._build(seed)

    def _build(self, seed: int) -> list[list[int]]:
        rng = random.Random(seed)
        by_gid: dict[int, list[int]] = defaultdict(list)
        singles: list[list[int]] = []
        for idx, it in enumerate(self.items):
            g = int(it["group_id"])
            if g > 0:
                by_gid[g].append(idx)
            else:
                singles.append([idx])
        units: list[list[int]] = []
        for g_idxs in by_gid.values():
            if len(g_idxs) <= 4:
                units.append(g_idxs)
            else:
                for k in range(0, len(g_idxs), 2):
                    units.append(g_idxs[k : k + 2])
        units.extend(singles)

        units.sort(
            key=lambda u: max(int(self.items[i]["length"]) for i in u) + rng.randint(-24, 24)
        )
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for u in units:
            u_max = max(int(self.items[i]["length"]) for i in u)
            new_max = max(cur_max, u_max)
            if cur and (len(cur) + len(u) > self.max_batch_size or new_max * (len(cur) + len(u)) > self.max_tokens):
                batches.append(cur)
                cur = list(u)
                cur_max = u_max
            else:
                cur.extend(u)
                cur_max = new_max
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return batches

    def set_epoch(self, ep: int) -> None:
        self._batches = self._build(self.seed + 1009 * (ep + 1))

    def __iter__(self):
        yield from self._batches

    def __len__(self) -> int:
        return len(self._batches)


def make_crosstok_collate_fn(s_pad_id: int, t_pad_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        bs = len(batch)
        ml_s = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        ml_t = ((max(len(x["t_input_ids"]) for x in batch) + 7) // 8) * 8

        s_ids = torch.full((bs, ml_s), s_pad_id, dtype=torch.long)
        s_am = torch.zeros((bs, ml_s), dtype=torch.long)
        labels = torch.zeros(bs, dtype=torch.long)
        group_ids = torch.zeros(bs, dtype=torch.long)
        hyp_mask = torch.zeros((bs, ml_s), dtype=torch.float32)
        span_labels = torch.full((bs, ml_s), -100, dtype=torch.long)

        t_ids = torch.full((bs, ml_t), t_pad_id, dtype=torch.long)
        t_am = torch.zeros((bs, ml_t), dtype=torch.long)
        t_hyp = torch.zeros((bs, ml_t), dtype=torch.float32)
        t_map = torch.zeros((bs, ml_s), dtype=torch.long)
        t_valid = torch.zeros((bs, ml_s), dtype=torch.bool)

        for i, x in enumerate(batch):
            ls = len(x["input_ids"])
            lt = len(x["t_input_ids"])
            s_ids[i, :ls] = torch.from_numpy(x["input_ids"].astype(np.int64, copy=False))
            s_am[i, :ls] = 1
            labels[i] = x["label"]
            group_ids[i] = x["group_id"]
            hyp_mask[i, :ls] = torch.from_numpy(x["hyp_mask"].astype(np.float32, copy=False))
            span_labels[i, :ls] = torch.from_numpy(x["span_labels"].astype(np.int64, copy=False))

            t_ids[i, :lt] = torch.from_numpy(x["t_input_ids"].astype(np.int64, copy=False))
            t_am[i, :lt] = 1
            t_hyp[i, :lt] = torch.from_numpy(x["t_hyp_mask"].astype(np.float32, copy=False))
            t_map[i, :ls] = torch.from_numpy(x["t_map"].astype(np.int64, copy=False))
            t_valid[i, :ls] = torch.from_numpy(x["t_valid"].astype(np.bool_, copy=False))

        return {
            "input_ids": s_ids,
            "attention_mask": s_am,
            "labels": labels,
            "group_ids": group_ids,
            "hyp_mask": hyp_mask,
            "span_labels": span_labels,
            "t_input_ids": t_ids,
            "t_attention_mask": t_am,
            "t_hyp_mask": t_hyp,
            "t_map": t_map,
            "t_valid": t_valid,
        }

    return _collate


def compute_fkd_grounded_loss(
    s_logits: torch.Tensor,
    s_hidden: torch.Tensor,
    labels: torch.Tensor,
    group_ids: torch.Tensor,
    hyp_mask: torch.Tensor,
    span_labels: torch.Tensor,
    t_z_al: torch.Tensor,
    t_mil: torch.Tensor,
    t_max: torch.Tensor,
    t_h_base_al: torch.Tensor,
    t_h_small_al: torch.Tensor,
    t_valid: torch.Tensor,
    projector: DualFeatureProjector,
    eff_feat_w: float = 0.35,
    outlier_weight: float = 0.002,
) -> tuple[torch.Tensor, dict[str, float]]:
    # 1. Hard-label Hybrid Exact-Span + MIL + Max + Dual-Direction Pairwise Ranking
    l_hard, st = compute_tok_mil_loss_v2(
        tok_logits_2=s_logits,
        labels=labels,
        group_ids=group_ids,
        hyp_mask=hyp_mask,
        span_labels=span_labels,
        use_pair_rank=True,
        label_smooth=0.02,
    )

    lg = s_logits.float()
    z_hal = lg[:, :, 1] - lg[:, :, 0]
    device = lg.device

    # 2. Teacher Ground-Truth Consistency Gate
    p_t_gold = torch.where(labels == 1, torch.sigmoid(-t_mil), torch.sigmoid(t_mil))
    w_gate = p_t_gold.clamp(min=0.15, max=1.0).detach()

    # 3. Cross-Tokenizer Temperature-Scaled Raw-Logit Token KD (T=2.5) + Z-Score + O3PD Ranking
    valid_t = t_valid & (hyp_mask > 0.5)
    valid_f = valid_t.float()
    per_ex_c = valid_f.sum(dim=1)
    has_e = per_ex_c > 0

    if has_e.any():
        T_tok = 2.5
        t_z_safe = t_z_al.masked_fill(~valid_t, 0.0)
        p_t_soft = torch.sigmoid(t_z_safe / T_tok).clamp(1e-5, 1.0 - 1e-5)
        h_t_soft = -(p_t_soft * p_t_soft.log() + (1.0 - p_t_soft) * (1.0 - p_t_soft).log())
        kl_soft = (F.binary_cross_entropy_with_logits(z_hal / T_tok, p_t_soft, reduction="none") - h_t_soft).clamp(min=0.0)
        per_ex_kd = (kl_soft * (T_tok * T_tok) * valid_f).sum(dim=1) / per_ex_c.clamp(min=1.0)
        l_tok_kd = (per_ex_kd[has_e] * w_gate[has_e]).mean()

        # Per-example Z-score standardized logit alignment
        cnt_2d = per_ex_c.clamp(min=1.0).unsqueeze(1)
        s_mean = (z_hal * valid_f).sum(dim=1, keepdim=True) / cnt_2d
        t_mean = (t_z_safe * valid_f).sum(dim=1, keepdim=True) / cnt_2d
        s_std = (((z_hal - s_mean).pow(2) * valid_f).sum(dim=1, keepdim=True) / cnt_2d + 1e-4).sqrt()
        t_std = (((t_z_safe - t_mean).pow(2) * valid_f).sum(dim=1, keepdim=True) / cnt_2d + 1e-4).sqrt()
        has_var = (per_ex_c >= 4) & (t_std.squeeze(1) > 0.25)
        if has_var.any():
            zstd_el = F.smooth_l1_loss((z_hal - s_mean) / s_std, (t_z_safe - t_mean) / t_std, reduction="none") * valid_f
            per_ex_zstd = zstd_el.sum(dim=1) / per_ex_c.clamp(min=1.0)
            l_zstd = (per_ex_zstd[has_var] * w_gate[has_var]).mean()
        else:
            l_zstd = torch.zeros((), device=device)

        # Intra-hypothesis pairwise ranking (O3PD)
        L = z_hal.shape[1]
        k_hi, k_lo = min(8, L), min(16, L)
        t_hi_vals, hi_idx = torch.topk(t_z_al.masked_fill(~valid_t, -1e4), k=k_hi, dim=1)
        t_lo_vals, lo_idx = torch.topk((-t_z_al).masked_fill(~valid_t, -1e4), k=k_lo, dim=1)
        t_lo_vals = -t_lo_vals
        s_hi = torch.gather(z_hal, 1, hi_idx)
        s_lo = torch.gather(z_hal, 1, lo_idx)
        t_gap = t_hi_vals.unsqueeze(2) - t_lo_vals.unsqueeze(1)
        s_gap = s_hi.unsqueeze(2) - s_lo.unsqueeze(1)
        pair_ok = (t_hi_vals.unsqueeze(2) > -500.0) & (t_lo_vals.unsqueeze(1) > -500.0) & (t_gap > 0.75)
        if pair_ok.any():
            rank_mat = F.softplus(-(s_gap - (0.5 * t_gap).clamp(max=2.0))) * pair_ok.float()
            pair_cnt = pair_ok.float().sum(dim=(1, 2))
            has_p = pair_cnt > 0
            l_o3pd = ((rank_mat.sum(dim=(1, 2))[has_p] / pair_cnt[has_p]) * w_gate[has_p]).mean()
        else:
            l_o3pd = torch.zeros((), device=device)

        # 4. Dual Penultimate Feature-KD over Hypothesis Tokens (0.65 Base 768-d + 0.35 Small 384-d)
        if eff_feat_w > 0.0:
            hs_v = s_hidden[valid_t].float()
            hb_t = F.normalize(t_h_base_al[valid_t].float(), dim=-1)
            hs_t = F.normalize(t_h_small_al[valid_t].float(), dim=-1)

            pb_s = F.normalize(projector.proj_base(hs_v), dim=-1)
            ps_s = F.normalize(projector.proj_small(hs_v), dim=-1)

            w_tok = w_gate.unsqueeze(1).expand_as(valid_t)[valid_t]
            w_norm = w_tok / w_tok.sum().clamp(min=1e-6)

            f_b = (1.0 - (pb_s * hb_t).sum(dim=-1)) + 0.25 * F.smooth_l1_loss(pb_s, hb_t, reduction="none").mean(dim=-1)
            f_s = (1.0 - (ps_s * hs_t).sum(dim=-1)) + 0.25 * F.smooth_l1_loss(ps_s, hs_t, reduction="none").mean(dim=-1)
            l_feat = ((0.65 * f_b + 0.35 * f_s) * w_norm).sum()
        else:
            l_feat = torch.zeros((), device=device)
    else:
        l_tok_kd = l_zstd = l_o3pd = l_feat = torch.zeros((), device=device)

    # 5. Soft-Dice Span-F1 Loss
    valid_sp = (span_labels != -100) & (hyp_mask > 0.5)
    y_sp = (span_labels == 1).float() * valid_sp.float()
    has_pos_sp = y_sp.sum(dim=1) > 0
    if has_pos_sp.any():
        p_sp = torch.sigmoid(z_hal) * valid_sp.float()
        inter = (p_sp * y_sp).sum(dim=1)
        denom = p_sp.sum(dim=1) + y_sp.sum(dim=1) + 1.0
        l_dice = (1.0 - (2.0 * inter + 1.0) / denom)[has_pos_sp].mean()
    else:
        l_dice = torch.zeros((), device=device)

    # 6. Bag-Level MIL KL + Pairwise MarginMSE + Max MSE
    z_mil, mil_valid = _topk_lme_mil(z_hal, hyp_mask, k=6, beta=2.0)
    z_max = z_hal.masked_fill(hyp_mask < 0.5, -1e4).max(dim=1).values
    if mil_valid.any():
        T_bag = 2.5
        p_t_mil = torch.sigmoid(t_mil[mil_valid] / T_bag).clamp(1e-5, 1.0 - 1e-5)
        h_t_mil = -(p_t_mil * p_t_mil.log() + (1.0 - p_t_mil) * (1.0 - p_t_mil).log())
        w_m = w_gate[mil_valid]
        kl_bag = (F.binary_cross_entropy_with_logits(z_mil[mil_valid] / T_bag, p_t_mil, reduction="none") - h_t_mil).clamp(min=0.0)
        l_bag_kl = (kl_bag * (T_bag * T_bag) * w_m).mean()
        s_b, t_b = z_mil[mil_valid], t_mil[mil_valid]
        w_pair = w_m.unsqueeze(1) * w_m.unsqueeze(0)
        l_margin = (F.smooth_l1_loss(s_b.unsqueeze(1) - s_b.unsqueeze(0), t_b.unsqueeze(1) - t_b.unsqueeze(0), reduction="none") * w_pair).sum() / w_pair.sum().clamp(min=1e-4)
        l_max_mse = (F.smooth_l1_loss(z_max[mil_valid], t_max[mil_valid], reduction="none") * w_m).mean()
    else:
        l_bag_kl = l_margin = l_max_mse = torch.zeros((), device=device)

    l_out = F.relu(s_hidden.float().abs() - 6.0).pow(2).mean() if outlier_weight > 0.0 else torch.zeros((), device=device)

    total = (
        0.45 * l_hard
        + 0.35 * l_tok_kd
        + 0.25 * l_zstd
        + 0.20 * l_o3pd
        + 0.20 * l_dice
        + 0.20 * l_bag_kl
        + 0.20 * l_margin
        + 0.10 * l_max_mse
        + eff_feat_w * l_feat
        + outlier_weight * l_out
    )
    st.update({
        "l_tok_kd": float(l_tok_kd.item()),
        "l_feat": float(l_feat.item()),
        "l_dice": float(l_dice.item()),
        "l_bkl": float(l_bag_kl.item()),
        "w_gate": float(w_gate.mean().item()),
    })
    return total, st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-model", type=str, default="Tamarillo/groundedness-guard-tiny-en")
    parser.add_argument("--teacher-base", type=str, default="Tamarillo/groundedness-guard-base")
    parser.add_argument("--teacher-small", type=str, default="Tamarillo/groundedness-guard-small")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--train-file", type=str, default="stage2_grounded_v2_1.jsonl")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--s-max-length", type=int, default=2560)
    parser.add_argument("--t-max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--max-batch-size", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--w-feat-kd", type=float, default=0.45)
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

    s_tok = AutoTokenizer.from_pretrained(args.init_model, use_fast=True)
    t_tok = AutoTokenizer.from_pretrained(args.teacher_base, use_fast=True)
    s_pad_id = s_tok.pad_token_id if s_tok.pad_token_id is not None else 0
    t_pad_id = t_tok.pad_token_id if t_tok.pad_token_id is not None else 0

    cfg = AutoConfig.from_pretrained(args.init_model, num_labels=2, id2label=TOK_ID2LABEL, label2id=TOK_LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForTokenClassification.from_pretrained(
        args.init_model, config=cfg, attn_implementation="eager"
    )
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    print(f"[grounded_fkd] Loading frozen bf16 teachers: {args.teacher_base} + {args.teacher_small} ...", flush=True)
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

    train_rows = _load_jsonl(data_dir / args.train_file)
    val_rows = _load_jsonl(data_dir / "val.jsonl")
    train_enc = encode_crosstok_rows(train_rows, s_tok, t_tok, s_max_len=args.s_max_length, t_max_len=args.t_max_length)
    val_enc = _encode_dataset(val_rows, s_tok, args.s_max_length, with_spans=True)
    del train_rows, val_rows
    gc.collect()

    tr_sampler = PairedTokenBudgetSampler(
        train_enc, max_batch_size=args.max_batch_size, max_tokens=args.max_tokens, seed=args.seed
    )
    tr_loader = DataLoader(
        ListDataset(train_enc),
        batch_sampler=tr_sampler,
        collate_fn=make_crosstok_collate_fn(s_pad_id, t_pad_id),
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        ListDataset(val_enc),
        batch_sampler=LengthBucketBatchSampler(val_enc, batch_size=16, paired=False, seed=args.seed),
        collate_fn=make_collate_fn(s_pad_id, with_spans=True),
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    steps_per_ep = max(1, math.ceil(len(tr_loader) / args.grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = max(120, int(0.10 * total_steps))
    eval_every = max(250, steps_per_ep // 2)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    proj_lr = args.lr * 4.0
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

    # Baseline val check BEFORE fine-tuning (so we only save if strictly stronger on val!)
    t0 = time.time()
    init_vm = evaluate_tok_v2(model, val_loader, device, use_bf16)
    init_vm["step"] = 0
    init_vm["weights"] = "init_v2"
    print(f"[val INIT_V2 @ 0] {json.dumps(init_vm)}", flush=True)
    best_score = float(init_vm["selection_score"])
    best_metrics = dict(init_vm)
    val_history: list[dict[str, Any]] = [init_vm]
    # Save init as fallback so out_dir is always valid
    model.save_pretrained(str(out_dir), safe_serialization=True)
    s_tok.save_pretrained(str(out_dir))

    print(
        f"[grounded_fkd] START {args.init_model}: rows={len(train_enc):,}, batches/ep={len(tr_loader):,}, "
        f"steps={total_steps:,}, lr={args.lr}, w_feat_kd={args.w_feat_kd}",
        flush=True,
    )
    global_step = 0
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
            gids = batch["group_ids"].to(device, non_blocking=True)
            hm = batch["hyp_mask"].to(device, non_blocking=True)
            spl = batch["span_labels"].to(device, non_blocking=True)

            t_ids = batch["t_input_ids"].to(device, non_blocking=True)
            t_am = batch["t_attention_mask"].to(device, non_blocking=True)
            t_hm = batch["t_hyp_mask"].to(device, non_blocking=True)
            t_map = batch["t_map"].to(device, non_blocking=True)
            t_valid = batch["t_valid"].to(device, non_blocking=True)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                    t_lg_b = t_base(input_ids=t_ids, attention_mask=t_am).logits.float()
                    t_lg_s = t_small(input_ids=t_ids, attention_mask=t_am).logits.float()
                    h_tb = tb_buf[0]
                    h_ts = ts_buf[0]
                t_z_b = (t_lg_b[:, :, 1] - t_lg_b[:, :, 0]).clamp(-10.0, 10.0)
                t_z_s = (t_lg_s[:, :, 1] - t_lg_s[:, :, 0]).clamp(-10.0, 10.0)
                t_z_ens = 0.65 * t_z_b + 0.35 * t_z_s
                t_mil, _ = _topk_lme_mil(t_z_ens, t_hm, k=6, beta=2.0)
                t_max = t_z_ens.masked_fill(t_hm < 0.5, -1e4).max(dim=1).values

                t_z_al = torch.gather(t_z_ens, 1, t_map)
                h_tb_al = torch.gather(h_tb, 1, t_map.unsqueeze(-1).expand(-1, -1, tb_h_dim))
                h_ts_al = torch.gather(h_ts, 1, t_map.unsqueeze(-1).expand(-1, -1, ts_h_dim))

            with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                s_logits = model(input_ids=ids, attention_mask=am).logits
                s_hidden = s_buf[0]

            eff_feat_w = args.w_feat_kd * min(1.0, global_step / max(1, warmup_steps))
            loss, st = compute_fkd_grounded_loss(
                s_logits=s_logits,
                s_hidden=s_hidden,
                labels=lbls,
                group_ids=gids,
                hyp_mask=hm,
                span_labels=spl,
                t_z_al=t_z_al,
                t_mil=t_mil,
                t_max=t_max,
                t_h_base_al=h_tb_al,
                t_h_small_al=h_ts_al,
                t_valid=t_valid,
                projector=projector,
                eff_feat_w=eff_feat_w,
            )

            if not torch.isfinite(loss):
                print(f"[warn] Non-finite loss at step={global_step}, skipping microbatch!", flush=True)
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                continue

            running["loss"] += float(loss.item())
            running["l_tok_kd"] += st["l_tok_kd"]
            running["l_feat"] += st["l_feat"]
            running["l_dice"] += st["l_dice"]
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

                if global_step % 200 == 0 or global_step == 10:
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
                        vm = evaluate_tok_v2(model, val_loader, device, use_bf16)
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
        "method": "crosstok_dual_penultimate_feature_kd_cortex_ls_spankd_rag2026",
        "init_model": args.init_model,
        "teachers": [args.teacher_base, args.teacher_small],
        "teacher_weights": [0.65, 0.35],
        "w_feat_kd": args.w_feat_kd,
        "train_rows": len(train_enc),
        "val_rows": len(val_enc),
        "train_runtime_sec": round(time.time() - t0, 1),
        "init_val_metrics": init_vm,
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[grounded_fkd] DONE!", json.dumps(best_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
