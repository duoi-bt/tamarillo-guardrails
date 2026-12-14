#!/usr/bin/env python3
"""Born-Again Dual-Teacher Ensemble Distillation + Crisp Hard-Negative Exclusion + Soft-Dice Span Loss
Trainer (v2.1) for `Tamarillo/pii-secrets-guard-{base,small}` (mmBERT-base 307.6M / mmBERT-small 140.7M).

Upgrades over v2:
  1. Born-Again Dual-Teacher Ensemble (`--teacher-dir` + optional `--teacher-dir-2`, same mmBERT tokenizer):
     Averages `0.5 * logit_t1 + 0.5 * logit_t2` online in bf16 (<0.9 GB VRAM), combining `base` v2's
     0.762 OOD-3 / 0.2% HN FPR with `small` v2's 0.914 Agent-PII / 0.983 Agent Secrets!
  2. Crisp Hard-Negative KD Masking (`kd_mask = valid & ~is_hn`): excludes verified hard-negative docs
     from soft T=2.0 KD blur so hard negatives receive 100% crisp gold `O` supervision (`hn_weight=2.2`).
  3. Foreground Soft-Dice Span Loss (`dice_weight=0.15`): directly optimizes foreground entity F1/Dice
     on fully-annotated docs alongside `PartialLabelNERLoss` + B-tag boundary sharpening (`b_weight=1.20`).
  4. EMA (`decay=0.996`), `num_workers=0`, strict validation selection (`0.60*micro_f1 + 0.35*macro_f1 - 0.10*hn_doc_fpr`).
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from taxonomy import BIO_LABELS, ID2LABEL, LABEL2ID
from train import load_jsonl
from train_v2 import (
    LengthBucketBatchSampler,
    ListDataset,
    ModelEMA,
    NUM_LABELS,
    _tokenize_rows_v2,
    evaluate_ner,
    make_collate_v2,
)


def compute_v2_1_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    o_masks: torch.Tensor,
    is_hn: torch.Tensor,
    hn_weight: float = 2.2,
    b_weight: float = 1.20,
    dice_weight: float = 0.15,
    teacher_logits: torch.Tensor | None = None,
    kd_weight: float = 0.38,
    kd_temp: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    lg = logits.float()  # (B, L, C)
    B, L, C = lg.shape
    valid = labels != -100
    if not valid.any():
        return torch.zeros((), device=lg.device, requires_grad=True), {"l_ner": 0.0, "l_kd": 0.0, "l_dice": 0.0}

    log_Z = torch.logsumexp(lg, dim=-1)  # (B, L)
    is_o = (labels == 0) & valid
    is_ent = (labels > 0) & valid

    # 1. Partial-Label Marginalized NER Loss + Crisp HN Precision Weight + B-Tag Boundary Weight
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

    # 2. Foreground Soft-Dice Loss on fully-annotated docs (where only O is allowed in o_masks -> sum == 1)
    l_dice = torch.zeros((), device=lg.device)
    if dice_weight > 0.0:
        full_ann = (o_masks.sum(dim=-1) == 1).unsqueeze(1) & valid
        if full_ann.any():
            p_fg = 1.0 - F.softmax(lg, dim=-1)[..., 0]
            y_fg = (labels > 0).float()
            pf = p_fg[full_ann]
            yf = y_fg[full_ann]
            inter = (pf * yf).sum()
            l_dice = 1.0 - (2.0 * inter + 1.0) / (pf.sum() + yf.sum() + 1.0)

    # 3. Online Dual-Teacher Ensemble KD — STRICTLY EXCLUDING hard negatives (`~is_hn`)!
    l_kd = torch.zeros((), device=lg.device)
    if teacher_logits is not None:
        kd_mask = valid & (~is_hn.unsqueeze(1))
        if kd_mask.any():
            t_lg = teacher_logits.float()
            s_v = lg[kd_mask]
            t_v = t_lg[kd_mask]
            p_t = F.softmax(t_v / kd_temp, dim=-1)
            log_p_s = F.log_softmax(s_v / kd_temp, dim=-1)
            l_kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (kd_temp ** 2)
            s_z = (s_v - s_v.mean(dim=-1, keepdim=True)) / (s_v.std(dim=-1, keepdim=True, unbiased=False) + 1e-5)
            t_z = (t_v - t_v.mean(dim=-1, keepdim=True)) / (t_v.std(dim=-1, keepdim=True, unbiased=False) + 1e-5)
            l_zmse = F.mse_loss(s_z, t_z)
            l_kd = 0.75 * l_kl + 0.25 * l_zmse
            total = (1.0 - kd_weight) * l_ner + kd_weight * l_kd + dice_weight * l_dice
        else:
            total = l_ner + dice_weight * l_dice
    else:
        total = l_ner + dice_weight * l_dice

    return total, {"l_ner": float(l_ner.item()), "l_kd": float(l_kd.item()), "l_dice": float(l_dice.item())}


def _load_frozen_teacher(path_or_id: str, device: str, amp_dtype: torch.dtype) -> nn.Module:
    print(f"[kd] Loading frozen bf16 teacher: {path_or_id} ...", flush=True)
    t = AutoModelForTokenClassification.from_pretrained(
        path_or_id, attn_implementation="eager", torch_dtype=amp_dtype
    )
    if hasattr(t.config, "reference_compile"):
        t.config.reference_compile = False
    t.to(device).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--teacher-dir", type=str, default="")
    ap.add_argument("--teacher-dir-2", type=str, default="")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=2.5)
    ap.add_argument("--lr", type=float, default=3.2e-5)
    ap.add_argument("--batch-size", type=int, default=14)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--hn-weight", type=float, default=2.2)
    ap.add_argument("--b-weight", type=float, default=1.20)
    ap.add_argument("--dice-weight", type=float, default=0.15)
    ap.add_argument("--kd-weight", type=float, default=0.38)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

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

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    config = AutoConfig.from_pretrained(args.base_model, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(config, "reference_compile"):
        config.reference_compile = False

    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, config=config, attn_implementation="eager", ignore_mismatched_sizes=True
    )
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    teachers: list[nn.Module] = []
    if args.teacher_dir:
        teachers.append(_load_frozen_teacher(args.teacher_dir, device, amp_dtype))
    if args.teacher_dir_2:
        teachers.append(_load_frozen_teacher(args.teacher_dir_2, device, amp_dtype))

    print("[train_v2_1] Loading & tokenizing datasets ...", flush=True)
    train_raw = load_jsonl(data_dir / "train.jsonl")
    val_raw = load_jsonl(data_dir / "val.jsonl")
    train_items = _tokenize_rows_v2(train_raw, tokenizer, max_length=args.max_length)
    val_items = _tokenize_rows_v2(val_raw, tokenizer, max_length=args.max_length)
    n_train, n_val = len(train_items), len(val_items)
    del train_raw, val_raw
    gc.collect()

    tr_sampler = LengthBucketBatchSampler(train_items, batch_size=args.batch_size, seed=args.seed, shuffle=True)
    va_sampler = LengthBucketBatchSampler(val_items, batch_size=24, seed=args.seed, shuffle=False)
    tr_loader = DataLoader(ListDataset(train_items), batch_sampler=tr_sampler, collate_fn=make_collate_v2(pad_id), num_workers=0, pin_memory=True)
    va_loader = DataLoader(ListDataset(val_items), batch_sampler=va_sampler, collate_fn=make_collate_v2(pad_id), num_workers=0, pin_memory=True)

    steps_per_ep = max(1, math.ceil(len(tr_loader) / args.grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = max(150, int(0.08 * total_steps))
    eval_every = max(350, steps_per_ep // 2)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    ema: ModelEMA | None = None

    print(
        f"[train_v2_1] {args.base_model}: train_win={n_train:,}, val_win={n_val:,}, steps={total_steps}, "
        f"lr={args.lr}, n_teachers={len(teachers)}, hn_w={args.hn_weight}, dice_w={args.dice_weight}",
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

            t_lg = None
            if teachers:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                        lg_sum = None
                        for tmod in teachers:
                            cur = tmod(input_ids=ids, attention_mask=am).logits.float()
                            lg_sum = cur if lg_sum is None else (lg_sum + cur)
                        t_lg = lg_sum / float(len(teachers))

            with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                logits = model(input_ids=ids, attention_mask=am).logits

            loss, st = compute_v2_1_loss(
                logits,
                lbls,
                om,
                hn,
                hn_weight=args.hn_weight,
                b_weight=args.b_weight,
                dice_weight=args.dice_weight,
                teacher_logits=t_lg,
                kd_weight=args.kd_weight,
            )
            running["loss"] += float(loss.item())
            running["l_ner"] += st["l_ner"]
            running["l_kd"] += st["l_kd"]
            running["l_dice"] += st["l_dice"]
            running_n += 1

            (loss / args.grad_accum).backward()
            accum += 1
            if accum == args.grad_accum or (step_idx + 1 == len(tr_loader)):
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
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
                    print(f"[{global_step:5d}/{total_steps}] lr={scheduler.get_last_lr()[0]:.2e} gnorm={gnorm:.2f} elapsed={time.time()-t0:.0f}s {avg}", flush=True)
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
                            tokenizer.save_pretrained(str(out_dir))
                            print(f"[ckpt] New best {tag.upper()} selection_score={best_score:.5f} saved!", flush=True)
                        if bak is not None:
                            ema.restore(model, bak)

    summary = {
        "version": "v2.1_born_again_dual_teacher",
        "base_model": args.base_model,
        "teacher_dir": args.teacher_dir or None,
        "teacher_dir_2": args.teacher_dir_2 or None,
        "max_length": args.max_length,
        "hn_weight": args.hn_weight,
        "b_weight": args.b_weight,
        "dice_weight": args.dice_weight,
        "kd_weight": args.kd_weight,
        "train_windows": n_train,
        "val_windows": n_val,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train_v2_1] DONE!", json.dumps(best_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
