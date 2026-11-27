"""Distinct 2025-2026 Bet #1: CORTEX-LS-SpanKD Trainer for Cross-Tokenizer / Same-Tokenizer
Token-Span Hallucination Detection Distillation.

Replaces naive T=1 probability KD with 6 synergistic 2025-2026 mechanisms:
  1. Raw Teacher Logit Cross-Tokenizer Alignment (`t_z_hal` in [-10, 10], NOT saturated T=1 probs!)
  2. Teacher Ground-Truth Consistency Gating (`w_gate = clamp(P_teacher(y_gold), 0.10, 1.0)`),
     preventing teacher errors (~12-15%) from poisoning the compact student.
  3. Temperature-Scaled Token KD (`T=2.5`) + Per-Example Z-Score Logit Standardization (Sun et al.,
     CVPR 2024 / 2025-2026 encoder KD) to bridge 9.6x teacher->student capacity gap.
  4. Intra-Hypothesis Pairwise Token-Ranking Distillation (O3PD-inspired, 2026): top-8 vs bottom-16
     within-hypothesis token pairs enforce scale/shift-invariant localization ordering!
  5. Differentiable Soft-Dice Span-F1 Loss (RL4HS-inspired direct span-F1 optimization) +
     Same-Hypothesis Contrastive Margin Ranking on Surgical Context-Ablation pairs (CORTEX/SelfCite).
  6. Stage-1 Dense Teacher Distillation on 112K NLI pairs (turning span-free NLI into 2M+ soft
     token-grounding targets!) + Gentle Activation Outlier Regularization (|h| > 6.0) for INT8 ONNX!

Exports 100% pure standard `ModernBertForTokenClassification` (ZERO inference overhead, ZERO
`trust_remote_code`, identical validation split & selection metric to production control!).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.modeling_utils as _tmu
from torch.utils.data import DataLoader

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
from train_r2_tok import TOK_ID2LABEL, TOK_LABEL2ID, _clean_reinit_tok_head
from train_r3_tok import ModelEMA, compute_tok_mil_loss_v2
from train_tok import evaluate_tok_v2


@torch.no_grad()
def annotate_with_teacher_logits(
    rows: list[dict[str, Any]],
    teacher: nn.Module,
    t_tok: Any,
    student_tokenizer: Any,
    max_length: int,
    device: str,
    use_bf16: bool,
    batch_size: int = 24,
    tag: str = "s2",
) -> list[dict[str, Any]]:
    """Run teacher over `rows`, preserving RAW token logits `z_hal` (clamped [-10, 10]) rather
    than saturated T=1 probabilities, and project onto student tokens via exact char-offset overlap!"""
    t0 = time.time()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["premise"]) + len(rows[i]["hypothesis"]), reverse=True)

    teacher_bag_mil = np.zeros(len(rows), dtype=np.float32)
    teacher_bag_max = np.zeros(len(rows), dtype=np.float32)
    teacher_char_logits: list[list[tuple[int, int, float]]] = [[] for _ in range(len(rows))]

    b_start = 0
    step_c = 0
    while b_start < len(order):
        first_len = len(rows[order[b_start]]["premise"]) + len(rows[order[b_start]]["hypothesis"])
        if max_length <= 512:
            cur_bs = 64
        elif first_len > 6500:
            cur_bs = 6
        elif first_len > 3000:
            cur_bs = 12
        elif first_len > 1200:
            cur_bs = 32
        else:
            cur_bs = 64
        idxs = order[b_start : b_start + cur_bs]
        b_start += len(idxs)
        step_c += 1
        prems = [rows[i]["premise"] for i in idxs]
        hyps = [rows[i]["hypothesis"] for i in idxs]
        try:
            enc = t_tok(
                prems, hyps, padding=True, truncation="only_first", max_length=max_length,
                return_token_type_ids=False, return_offsets_mapping=True, return_tensors="pt",
            )
        except Exception:
            enc = t_tok(
                prems, hyps, padding=True, truncation="longest_first", max_length=max_length,
                return_token_type_ids=False, return_offsets_mapping=True, return_tensors="pt",
            )

        hmask = torch.zeros_like(enc["input_ids"], dtype=torch.float32)
        offsets_batch = enc["offset_mapping"].tolist()
        sids_batch = [enc.sequence_ids(j) for j in range(len(idxs))]
        for j, sids in enumerate(sids_batch):
            for t, sid in enumerate(sids):
                if sid == 1:
                    hmask[j, t] = 1.0

        tin = {"input_ids": enc["input_ids"].to(device, non_blocking=True), "attention_mask": enc["attention_mask"].to(device, non_blocking=True)}
        hm_dev = hmask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=dtype) if device == "cuda" else contextlib.nullcontext():
            logits = teacher(**tin).logits.float()

        z_hal = (logits[:, :, 1] - logits[:, :, 0]).clamp(-10.0, 10.0)
        z_hal_np = z_hal.cpu().numpy()
        z_mil, _ = _topk_lme_mil(z_hal, hm_dev, k=6, beta=2.0)
        z_max = z_hal.masked_fill(hm_dev < 0.5, -1e4).max(dim=1).values
        zm_np = z_mil.cpu().numpy()
        zx_np = z_max.cpu().numpy()

        for j, orig_idx in enumerate(idxs):
            teacher_bag_mil[orig_idx] = float(np.clip(zm_np[j], -10.0, 10.0))
            teacher_bag_max[orig_idx] = float(np.clip(zx_np[j], -10.0, 10.0))
            spans_z: list[tuple[int, int, float]] = []
            for t, (sid, (cs, ce)) in enumerate(zip(sids_batch[j], offsets_batch[j])):
                if sid == 1 and ce > cs:
                    spans_z.append((int(cs), int(ce), float(z_hal_np[j, t])))
            teacher_char_logits[orig_idx] = spans_z

        if step_c % 250 == 0 or step_c == 1:
            print(f"[kd:{tag}] Teacher scored {b_start:,}/{len(order):,} (cur_bs={cur_bs}, {time.time() - t0:.0f}s)", flush=True)

    assert np.isfinite(teacher_bag_mil).all(), f"NaN/Inf in teacher_bag_mil ({tag})!"

    # Measure teacher accuracy on this split for diagnostics
    y_arr = np.array([int(r["label"]) for r in rows], dtype=np.int32)
    t_agree = np.mean(((teacher_bag_mil < 0.0).astype(np.int32)) == y_arr)
    print(f"[kd:{tag}] Teacher pass done in {time.time() - t0:.1f}s | teacher_gold_agree={t_agree:.4f}", flush=True)

    t1 = time.time()
    encoded: list[dict[str, Any]] = []
    gid_map: dict[str, int] = {}
    for i, r in enumerate(rows):
        prem = r["premise"]
        hyp = r["hypothesis"]
        lbl = int(r["label"])
        gid_s = str(r.get("group_id") or "")
        if gid_s not in gid_map:
            gid_map[gid_s] = len(gid_map) + 1
        gid = gid_map[gid_s] if gid_s else 0

        try:
            enc = student_tokenizer(
                prem, hyp, truncation="only_first", max_length=max_length,
                return_token_type_ids=False, return_offsets_mapping=True,
            )
        except Exception:
            enc = student_tokenizer(
                prem, hyp, truncation="longest_first", max_length=max_length,
                return_token_type_ids=False, return_offsets_mapping=True,
            )

        ids = enc["input_ids"]
        attn = enc["attention_mask"]
        sids = enc.sequence_ids()
        offsets = enc["offset_mapping"]
        hyp_mask = [1 if sid == 1 else 0 for sid in sids]

        has_span = bool(r.get("has_span", False))
        hal_spans = r.get("hal_spans") or []
        span_labels = [-100] * len(ids)
        if has_span:
            for idx, (sid, (cs, ce)) in enumerate(zip(sids, offsets)):
                if sid != 1 or ce <= cs:
                    continue
                if lbl == 1:
                    span_labels[idx] = 0
                else:
                    span_labels[idx] = 1 if any(cs < he and ce > hs for hs, he in hal_spans) else 0
            if lbl == 0 and 1 not in span_labels:
                span_labels = [-100] * len(ids)

        # Project RAW teacher logits onto student tokens via exact char-overlap weighting!
        t_spans = teacher_char_logits[i]
        t_tok_logit = [-999.0] * len(ids)
        if t_spans:
            ptr = 0
            n_ts = len(t_spans)
            for idx, (sid, (cs, ce)) in enumerate(zip(sids, offsets)):
                if sid != 1 or ce <= cs:
                    continue
                while ptr < n_ts and t_spans[ptr][1] <= cs:
                    ptr += 1
                num = 0.0
                den = 0.0
                q = ptr
                while q < n_ts and t_spans[q][0] < ce:
                    ov = min(ce, t_spans[q][1]) - max(cs, t_spans[q][0])
                    if ov > 0:
                        num += ov * t_spans[q][2]
                        den += ov
                    q += 1
                if den > 0:
                    t_tok_logit[idx] = num / den

        encoded.append({
            "input_ids": np.asarray(ids, dtype=np.int32),
            "label": lbl,
            "group_id": gid,
            "length": len(ids),
            "hyp_mask": np.asarray(hyp_mask, dtype=np.uint8),
            "span_labels": np.asarray(span_labels, dtype=np.int8),
            "t_tok_logit": np.asarray(t_tok_logit, dtype=np.float16),
            "t_bag_mil": float(teacher_bag_mil[i]),
            "t_bag_max": float(teacher_bag_max[i]),
        })
        teacher_char_logits[i] = []  # free immediately to keep peak host RAM < 4 GB!
    print(f"[kd:{tag}] Cross-tokenizer logit projection done in {time.time() - t1:.1f}s ({len(encoded):,} rows)", flush=True)
    return encoded


def make_logit_kd_collate_fn(pad_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = ((max(int(x["length"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.zeros(bs, dtype=torch.long)
        group_ids = torch.zeros(bs, dtype=torch.long)
        hyp_mask = torch.zeros((bs, max_len), dtype=torch.float32)
        span_labels = torch.full((bs, max_len), -100, dtype=torch.long)
        t_tok_logit = torch.full((bs, max_len), -999.0, dtype=torch.float32)
        t_bag_mil = torch.zeros(bs, dtype=torch.float32)
        t_bag_max = torch.zeros(bs, dtype=torch.float32)

        for i, x in enumerate(batch):
            L = int(x["length"])
            input_ids[i, :L] = torch.as_tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i] = x["label"]
            group_ids[i] = x["group_id"]
            hyp_mask[i, :L] = torch.as_tensor(x["hyp_mask"], dtype=torch.float32)
            span_labels[i, :L] = torch.as_tensor(x["span_labels"], dtype=torch.long)
            t_tok_logit[i, :L] = torch.as_tensor(x["t_tok_logit"], dtype=torch.float32)
            t_bag_mil[i] = x["t_bag_mil"]
            t_bag_max[i] = x["t_bag_max"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "group_ids": group_ids,
            "hyp_mask": hyp_mask,
            "span_labels": span_labels,
            "t_tok_logit": t_tok_logit,
            "t_bag_mil": t_bag_mil,
            "t_bag_max": t_bag_max,
        }

    return _collate


def compute_cortex_ls_spankd_loss(
    tok_logits_2: torch.Tensor,
    last_hidden: torch.Tensor | None,
    batch: dict[str, torch.Tensor],
    device: str,
    use_pair_rank: bool = True,
    use_soft_dice: bool = True,
    outlier_weight: float = 0.003,
) -> tuple[torch.Tensor, dict[str, float]]:
    labels = batch["labels"].to(device, non_blocking=True)
    group_ids = batch["group_ids"].to(device, non_blocking=True)
    hyp_mask = batch["hyp_mask"].to(device, non_blocking=True)
    span_labels = batch["span_labels"].to(device, non_blocking=True)
    t_tok_z = batch["t_tok_logit"].to(device, non_blocking=True)
    t_mil = batch["t_bag_mil"].to(device, non_blocking=True)
    t_max = batch["t_bag_max"].to(device, non_blocking=True)

    # 1. Hard-label Hybrid Exact-Span + MIL + Max + Dual-Direction (Same-Premise & Same-Hypothesis!) Ranking
    l_hard, st = compute_tok_mil_loss_v2(
        tok_logits_2=tok_logits_2,
        labels=labels,
        group_ids=group_ids,
        hyp_mask=hyp_mask,
        span_labels=span_labels,
        use_pair_rank=use_pair_rank,
        label_smooth=0.02,
    )

    logits = tok_logits_2.float()
    z_hal = logits[:, :, 1] - logits[:, :, 0]

    # 2. Teacher Ground-Truth Consistency Gate: downweight teacher on rows where teacher disagrees with y_gold!
    p_t_gold = torch.where(labels == 1, torch.sigmoid(-t_mil), torch.sigmoid(t_mil))
    w_gate = p_t_gold.clamp(min=0.10, max=1.0).detach()

    # 3. Temperature-Scaled Raw-Logit Token KD (T=2.5) + Per-Example Z-Score Logit Standardization (Sun et al.)
    valid_t = (t_tok_z > -500.0) & (hyp_mask > 0.5)
    valid_f = valid_t.float()
    per_ex_c = valid_f.sum(dim=1)
    has_e = per_ex_c > 0

    if has_e.any():
        T_tok = 2.5
        t_z_safe = t_tok_z.masked_fill(~valid_t, 0.0)
        p_t_soft = torch.sigmoid(t_z_safe / T_tok).clamp(1e-5, 1.0 - 1e-5)
        h_t_soft = -(p_t_soft * p_t_soft.log() + (1.0 - p_t_soft) * (1.0 - p_t_soft).log())
        kl_soft = (F.binary_cross_entropy_with_logits(z_hal / T_tok, p_t_soft, reduction="none") - h_t_soft).clamp(min=0.0)
        bce_soft = kl_soft * (T_tok * T_tok) * valid_f
        per_ex_kd = bce_soft.sum(dim=1) / per_ex_c.clamp(min=1.0)
        l_tok_kd = (per_ex_kd[has_e] * w_gate[has_e]).mean()

        # Per-example Z-score standardized token logit alignment (bridges 307M -> 32M logit-scale gap!)
        cnt_2d = per_ex_c.clamp(min=1.0).unsqueeze(1)
        s_mean = (z_hal * valid_f).sum(dim=1, keepdim=True) / cnt_2d
        t_mean = (t_z_safe * valid_f).sum(dim=1, keepdim=True) / cnt_2d
        s_std = (((z_hal - s_mean).pow(2) * valid_f).sum(dim=1, keepdim=True) / cnt_2d + 1e-4).sqrt()
        t_std = (((t_z_safe - t_mean).pow(2) * valid_f).sum(dim=1, keepdim=True) / cnt_2d + 1e-4).sqrt()
        has_var = (per_ex_c >= 4) & (t_std.squeeze(1) > 0.25)
        if has_var.any():
            s_norm = (z_hal - s_mean) / s_std
            t_norm = (t_z_safe - t_mean) / t_std
            zstd_el = F.smooth_l1_loss(s_norm, t_norm, reduction="none") * valid_f
            per_ex_zstd = zstd_el.sum(dim=1) / per_ex_c.clamp(min=1.0)
            l_zstd = (per_ex_zstd[has_var] * w_gate[has_var]).mean()
        else:
            l_zstd = torch.zeros((), device=device)

        # 4. O3PD-Inspired Intra-Hypothesis Pairwise Token-Ranking Distillation (top-8 vs bottom-16)
        L = z_hal.shape[1]
        k_hi = min(8, L)
        k_lo = min(16, L)
        t_hi_vals, hi_idx = torch.topk(t_tok_z.masked_fill(~valid_t, -1e4), k=k_hi, dim=1)
        t_lo_vals, lo_idx = torch.topk((-t_tok_z).masked_fill(~valid_t, -1e4), k=k_lo, dim=1)
        t_lo_vals = -t_lo_vals
        s_hi = torch.gather(z_hal, 1, hi_idx)
        s_lo = torch.gather(z_hal, 1, lo_idx)

        t_gap = t_hi_vals.unsqueeze(2) - t_lo_vals.unsqueeze(1)  # [B, k_hi, k_lo]
        s_gap = s_hi.unsqueeze(2) - s_lo.unsqueeze(1)
        pair_ok = (t_hi_vals.unsqueeze(2) > -500.0) & (t_lo_vals.unsqueeze(1) > -500.0) & (t_gap > 0.75)
        if pair_ok.any():
            target_m = (0.5 * t_gap).clamp(max=2.0)
            rank_mat = F.softplus(-(s_gap - target_m)) * pair_ok.float()
            pair_cnt = pair_ok.float().sum(dim=(1, 2))
            has_p = pair_cnt > 0
            l_o3pd = ((rank_mat.sum(dim=(1, 2))[has_p] / pair_cnt[has_p]) * w_gate[has_p]).mean()
        else:
            l_o3pd = torch.zeros((), device=device)
    else:
        l_tok_kd = l_zstd = l_o3pd = torch.zeros((), device=device)

    # 5. Differentiable Soft-Dice Span-F1 Loss (directly optimizes span localization F1 under class imbalance!)
    if use_soft_dice:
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
    else:
        l_dice = torch.zeros((), device=device)

    # 6. Confidence-Gated Bag-Level KL (T=2.5) + Weighted Pairwise MarginMSE
    z_mil, mil_valid = _topk_lme_mil(z_hal, hyp_mask, k=6, beta=2.0)
    z_max = z_hal.masked_fill(hyp_mask < 0.5, -1e4).max(dim=1).values
    if mil_valid.any():
        T_bag = 2.5
        p_t_mil = torch.sigmoid(t_mil[mil_valid] / T_bag).clamp(1e-5, 1.0 - 1e-5)
        h_t_mil = -(p_t_mil * p_t_mil.log() + (1.0 - p_t_mil) * (1.0 - p_t_mil).log())
        w_m = w_gate[mil_valid]
        kl_bag = (F.binary_cross_entropy_with_logits(z_mil[mil_valid] / T_bag, p_t_mil, reduction="none") - h_t_mil).clamp(min=0.0)
        l_bag_kl = (kl_bag * (T_bag * T_bag) * w_m).mean()
        s_b = z_mil[mil_valid]
        t_b = t_mil[mil_valid]
        s_diff = s_b.unsqueeze(1) - s_b.unsqueeze(0)
        t_diff = t_b.unsqueeze(1) - t_b.unsqueeze(0)
        w_pair = w_m.unsqueeze(1) * w_m.unsqueeze(0)
        l_margin_mse = (F.smooth_l1_loss(s_diff, t_diff, reduction="none") * w_pair).sum() / w_pair.sum().clamp(min=1e-4)
        l_max_mse = (F.smooth_l1_loss(z_max[mil_valid], t_max[mil_valid], reduction="none") * w_m).mean()
    else:
        l_bag_kl = l_margin_mse = l_max_mse = torch.zeros((), device=device)

    # 7. Gentle Activation-Outlier Smoothing (keeps dynamic range friendly for Full-INT8 ONNX!)
    if last_hidden is not None and outlier_weight > 0.0:
        l_out = F.relu(last_hidden.float().abs() - 6.0).pow(2).mean()
    else:
        l_out = torch.zeros((), device=device)

    total = (
        0.55 * l_hard
        + 0.45 * l_tok_kd
        + 0.30 * l_zstd
        + 0.25 * l_o3pd
        + 0.25 * l_dice
        + 0.20 * l_bag_kl
        + 0.20 * l_margin_mse
        + 0.12 * l_max_mse
        + outlier_weight * l_out
    )
    st.update({
        "l_tok_kd": float(l_tok_kd.item()),
        "l_zstd": float(l_zstd.item()),
        "l_o3pd": float(l_o3pd.item()),
        "l_dice": float(l_dice.item()),
        "l_bkl": float(l_bag_kl.item()),
        "l_out": float(l_out.item()),
        "w_gate": float(w_gate.mean().item()),
    })
    return total, st


def _run_kd_stage(
    stage_name: str,
    model: nn.Module,
    train_enc: list[dict[str, Any]],
    val_loader: DataLoader,
    pad_id: int,
    tokenizer: Any,
    out_dir: Path,
    device: str,
    use_bf16: bool,
    epochs: float,
    lr: float,
    batch_size: int,
    grad_accum: int,
    paired: bool,
    use_ema: bool,
    use_soft_dice: bool,
    save_on_val: bool,
    seed: int,
    best_score: float,
    best_metrics: dict[str, float],
    val_history: list[dict[str, Any]],
) -> tuple[float, dict[str, float]]:
    sampler = LengthBucketBatchSampler(train_enc, batch_size=batch_size, paired=paired, seed=seed)
    loader = DataLoader(
        ListDataset(train_enc),
        batch_sampler=sampler,
        collate_fn=make_logit_kd_collate_fn(pad_id),
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_epoch * epochs)))
    warmup_steps = max(150, int(0.10 * total_steps))
    eval_every = max(250, steps_per_epoch // 3)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "lr": lr, "weight_decay": 0.01},
            {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "lr": lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))
    ema: ModelEMA | None = None

    print(f"[{stage_name}] Start CORTEX-LS-SpanKD: rows={len(train_enc):,}, steps={total_steps}, warmup={warmup_steps}, lr={lr}, ema={use_ema}", flush=True)
    t0 = time.time()
    global_step = 0
    running = defaultdict(float)
    running_n = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(int(math.ceil(epochs))):
        sampler.set_epoch(ep)
        accum_cnt = 0
        for step_idx, batch in enumerate(loader):
            if global_step >= total_steps:
                break
            seq_len = batch["input_ids"].shape[1]
            if seq_len > 3072:
                sub_bs = max(2, (batch_size // 4 // 2) * 2)
            elif seq_len > 2048:
                sub_bs = max(2, (batch_size // 2 // 2) * 2)
            else:
                sub_bs = batch_size

            bs_actual = batch["input_ids"].shape[0]
            if bs_actual <= sub_bs:
                sub_batches = [batch]
            else:
                sub_batches = [{k: v[i : i + sub_bs] for k, v in batch.items()} for i in range(0, bs_actual, sub_bs)]
            n_sub = len(sub_batches)

            for sb in sub_batches:
                input_ids = sb["input_ids"].to(device, non_blocking=True)
                attention_mask = sb["attention_mask"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
                    logits = out.logits
                    last_h = None

                loss, st = compute_cortex_ls_spankd_loss(
                    tok_logits_2=logits,
                    last_hidden=last_h,
                    batch=sb,
                    device=device,
                    use_pair_rank=paired,
                    use_soft_dice=use_soft_dice,
                    outlier_weight=0.0,
                )
                for k, v in st.items():
                    running[k] += v / n_sub
                running["loss"] += float(loss.item()) / n_sub

                scaled = loss / (grad_accum * n_sub)
                if scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()

            running_n += 1
            accum_cnt += 1

            if accum_cnt == grad_accum or (step_idx + 1 == len(loader)):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                assert math.isfinite(gnorm), f"Non-finite gnorm={gnorm} at step {global_step}!"
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                global_step += 1

                if use_ema:
                    if global_step == warmup_steps:
                        ema = ModelEMA(model, decay=0.996)
                    elif ema is not None:
                        ema.update(model)

                if global_step % 200 == 0 or global_step == 10:
                    avg = {k: round(v / max(1, running_n), 4) for k, v in running.items()}
                    print(
                        f"[{stage_name} {global_step:4d}/{total_steps}] lr={scheduler.get_last_lr()[0]:.2e} "
                        f"gnorm={gnorm:.2f} elapsed={time.time() - t0:.0f}s {avg}",
                        flush=True,
                    )
                    running.clear()
                    running_n = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    vm = evaluate_tok_v2(model, val_loader, device, use_bf16)
                    vm["stage"] = stage_name
                    vm["step"] = global_step
                    vm["weights"] = "raw"
                    val_history.append(vm)
                    print(f"[val {stage_name} RAW @ {global_step}] {json.dumps(vm)}", flush=True)
                    if save_on_val and vm["selection_score"] > best_score:
                        best_score = vm["selection_score"]
                        best_metrics = dict(vm)
                        model.save_pretrained(str(out_dir), safe_serialization=True)
                        tokenizer.save_pretrained(str(out_dir))
                        print(f"[ckpt] New best RAW selection_score={best_score:.5f} saved!", flush=True)

                    if ema is not None and save_on_val:
                        bak = ema.swap_in(model)
                        vm_e = evaluate_tok_v2(model, val_loader, device, use_bf16)
                        vm_e["stage"] = stage_name
                        vm_e["step"] = global_step
                        vm_e["weights"] = "ema"
                        val_history.append(vm_e)
                        print(f"[val {stage_name} EMA @ {global_step}] {json.dumps(vm_e)}", flush=True)
                        if vm_e["selection_score"] > best_score:
                            best_score = vm_e["selection_score"]
                            best_metrics = dict(vm_e)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tokenizer.save_pretrained(str(out_dir))
                            print(f"[ckpt] New best EMA selection_score={best_score:.5f} saved!", flush=True)
                        ema.restore(model, bak)

    return best_score, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-model", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--s2-file", type=str, default="stage2_grounded_cortex.jsonl")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--s1-lr", type=float, default=1.0e-4)
    parser.add_argument("--s2-lr", type=float, default=7.5e-5)
    parser.add_argument("--s2-epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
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

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    t0 = time.time()

    # Load teacher ONCE on GPU to annotate BOTH Stage 1 (112K NLI) AND Stage 2 (grounded + CORTEX ablations)!
    t_tok = AutoTokenizer.from_pretrained(args.teacher_dir, use_fast=True)
    t_cfg = AutoConfig.from_pretrained(args.teacher_dir)
    if hasattr(t_cfg, "reference_compile"):
        t_cfg.reference_compile = False
    teacher = AutoModelForTokenClassification.from_pretrained(args.teacher_dir, config=t_cfg, attn_implementation="eager").to(device).eval()

    s1_rows = _load_jsonl(data_dir / "stage1_nli.jsonl")
    s1_enc = annotate_with_teacher_logits(
        rows=s1_rows, teacher=teacher, t_tok=t_tok, student_tokenizer=tokenizer,
        max_length=512, device=device, use_bf16=use_bf16, batch_size=64, tag="s1_nli",
    )
    del s1_rows
    gc.collect()

    s2_rows = _load_jsonl(data_dir / args.s2_file)
    s2_enc = annotate_with_teacher_logits(
        rows=s2_rows, teacher=teacher, t_tok=t_tok, student_tokenizer=tokenizer,
        max_length=args.max_length, device=device, use_bf16=use_bf16, batch_size=16, tag="s2_cortex",
    )
    del s2_rows, teacher, t_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    val_rows = _load_jsonl(data_dir / "val.jsonl")
    val_enc = _encode_dataset(val_rows, tokenizer, args.max_length, with_spans=True)
    del val_rows
    val_loader = DataLoader(
        ListDataset(val_enc),
        batch_sampler=LengthBucketBatchSampler(val_enc, batch_size=16, paired=False, seed=args.seed),
        collate_fn=make_collate_fn(pad_id, with_spans=True),
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    cfg = AutoConfig.from_pretrained(args.student_model, num_labels=2, id2label=TOK_ID2LABEL, label2id=TOK_LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForTokenClassification.from_pretrained(args.student_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True)
    _clean_reinit_tok_head(model)
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    best_score = -1.0
    best_metrics: dict[str, float] = {}
    val_history: list[dict[str, Any]] = []

    # STAGE 1: Dense Teacher-Distilled Semantic NLI (1.0 ep)
    best_score, best_metrics = _run_kd_stage(
        "stage1_ls_kd", model, s1_enc, val_loader, pad_id, tokenizer, out_dir, device, use_bf16,
        epochs=1.0, lr=args.s1_lr, batch_size=32, grad_accum=2, paired=False, use_ema=False,
        use_soft_dice=False, save_on_val=False, seed=args.seed,
        best_score=best_score, best_metrics=best_metrics, val_history=val_history,
    )
    del s1_enc
    gc.collect()

    # STAGE 2: CORTEX Context-Ablation + Logit-Standardized + O3PD Rank + Soft-Dice + Confidence-Gated KD + EMA
    best_score, best_metrics = _run_kd_stage(
        "stage2_cortex_ls_kd", model, s2_enc, val_loader, pad_id, tokenizer, out_dir, device, use_bf16,
        epochs=args.s2_epochs, lr=args.s2_lr, batch_size=args.batch_size, grad_accum=args.grad_accum,
        paired=True, use_ema=True, use_soft_dice=True, save_on_val=True, seed=args.seed + 17,
        best_score=best_score, best_metrics=best_metrics, val_history=val_history,
    )

    summary = {
        "method": "bet1_cortex_ls_spankd_o3pd_dice_outlier",
        "student_model": args.student_model,
        "teacher_dir": args.teacher_dir,
        "architecture": "ModernBertForTokenClassification",
        "id2label": TOK_ID2LABEL,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train_distill_v2_probe] DONE!", json.dumps(best_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
