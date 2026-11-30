"""Production Trainer v2 for Tamarillo/ai-text-forensics-guard (Family #7 v2).

Supports BOTH:
  - Stage 1 Teacher Training (`base-en` v2 on `answerdotai/ModernBERT-large`):
      * Asymmetric Low-FPR BCE (`--fp-weight 2.0` on human y=0 rows -> crushes ESL/formal human FPR!)
      * Paired Clean-vs-Attacked/Humanized Symmetric KL Consistency (`--lam-kl 0.30`) in a single forward pass
      * EMA weight averaging (`decay=0.996`) + strict validation-only checkpoint selection
      * Post-training validation temperature scaling (`calibration.json`)
  - Stage 2 OOM-Safe Teacher Distillation (`small-en` v2 on `ModernBERT-base` & `tiny-en` v2 on `ettin-encoder-32m`):
      * Pass `--teacher-dir /path/to/base-en-v2` to pre-cache teacher scalar logits `z_t = logit_1 - logit_0`
        using conservative max-item-length batching + automatic `bs=1` OOM fallback (`attn_implementation="eager"`).
      * Combines Hard Low-FPR BCE + Paired Paraphrase KL + MarginMSE + Z-Score Logit-Standardized KD!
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
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from schema import ID2LABEL, LABEL2ID
from train import (
    GroupLengthBatchSampler,
    ListDataset,
    ModelEMA,
    _clean_reinit_seq_head,
    _load_jsonl,
    compute_ece_brier,
    evaluate,
    fit_temperature,
    tpr_at_fpr,
)


@torch.no_grad()
def _precompute_teacher_logits(
    teacher_dir: str,
    rows: list[dict[str, Any]],
    max_length: int,
    device: str,
) -> np.ndarray:
    """OOM-safe teacher margin precomputation under `eager` attention (sizes batch by LONGEST item!)."""
    t0 = time.time()
    print(f"[kd] Loading teacher from {teacher_dir} (attn_implementation='eager') ...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_dir, use_fast=True)
    t_mod = AutoModelForSequenceClassification.from_pretrained(teacher_dir, attn_implementation="eager")
    if hasattr(t_mod.config, "reference_compile"):
        t_mod.config.reference_compile = False
    t_mod.to(device).eval()

    n = len(rows)
    lens = [len(r["text"]) for r in rows]
    order = sorted(range(n), key=lambda i: lens[i])
    z_out = np.zeros(n, dtype=np.float32)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    i = 0
    while i < n:
        cand_bs = 64
        for test_bs in (64, 32, 16, 8, 4, 2, 1):
            end_idx = min(n - 1, i + test_bs - 1)
            max_ch = lens[order[end_idx]]
            if max_ch <= 600:
                cand_bs = min(test_bs, 64)
                break
            if max_ch <= 1400 and test_bs <= 32:
                cand_bs = test_bs
                break
            if max_ch <= 2800 and test_bs <= 16:
                cand_bs = test_bs
                break
            if max_ch <= 5200 and test_bs <= 8:
                cand_bs = test_bs
                break
            if max_ch <= 8500 and test_bs <= 4:
                cand_bs = test_bs
                break
            if test_bs == 1:
                cand_bs = 1
        idxs = order[i : i + cand_bs]
        try:
            enc = t_tok(
                [rows[k]["text"] for k in idxs],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                lg = t_mod(**enc).logits.float()
            zv = (lg[:, 1] - lg[:, 0]).cpu().numpy()
            for k, val in zip(idxs, zv):
                z_out[k] = float(val)
            del enc, lg
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for k in idxs:
                enc1 = t_tok(
                    [rows[k]["text"]],
                    truncation=True,
                    max_length=max_length,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )
                enc1 = {kk: vv.to(device) for kk, vv in enc1.items()}
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                    lg1 = t_mod(**enc1).logits.float()
                z_out[k] = float((lg1[0, 1] - lg1[0, 0]).cpu().item())
                del enc1, lg1
        i += len(idxs)
        if (i % 10000) < len(idxs) or i >= n:
            print(f"[kd] Cached {min(i, n):,}/{n:,} teacher margins ({time.time() - t0:.1f}s)", flush=True)

    del t_mod, t_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return z_out


def _encode_rows_v2(rows: list[dict[str, Any]], tok: Any, max_len: int, teacher_z: np.ndarray | None = None) -> list[dict[str, Any]]:
    out = []
    gid_map: dict[str, int] = {}
    for i in range(0, len(rows), 512):
        ch = rows[i : i + 512]
        enc = tok([r["text"] for r in ch], truncation=True, max_length=max_len, return_token_type_ids=False)
        for j, (r, ids, am) in enumerate(zip(ch, enc["input_ids"], enc["attention_mask"])):
            gs = str(r.get("group_id") or "")
            if gs:
                if gs not in gid_map:
                    gid_map[gs] = len(gid_map) + 1
                gid = gid_map[gs]
            else:
                gid = 0
            item: dict[str, Any] = {
                "input_ids": ids,
                "attention_mask": am,
                "label": int(r["label"]),
                "group_id": gid,
                "length": len(ids),
            }
            if teacher_z is not None:
                item["teacher_z"] = float(teacher_z[i + j])
            out.append(item)
    return out


def make_collate_v2(pad_id: int, has_kd: bool):
    def _fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        am = torch.zeros((bs, ml), dtype=torch.long)
        y = torch.zeros(bs, dtype=torch.long)
        g = torch.zeros(bs, dtype=torch.long)
        tz = torch.zeros(bs, dtype=torch.float32) if has_kd else None
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            am[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            y[i] = x["label"]
            g[i] = x["group_id"]
            if tz is not None:
                tz[i] = x["teacher_z"]
        res = {"input_ids": ids, "attention_mask": am, "labels": y, "group_ids": g}
        if tz is not None:
            res["teacher_z"] = tz
        return res

    return _fn


def compute_loss_v2(
    logits: torch.Tensor,
    labels: torch.Tensor,
    group_ids: torch.Tensor,
    fp_weight: float = 2.0,
    lam_kl: float = 0.30,
    teacher_z: torch.Tensor | None = None,
    kd_weight: float = 0.45,
    kd_temp: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits32 = logits.float()
    z = logits32[:, 1] - logits32[:, 0]
    y = labels.float()
    y_sm = y * 0.975 + 0.0125
    w = torch.where(labels == 0, torch.full_like(y, fp_weight), torch.ones_like(y))
    l_bce = (F.binary_cross_entropy_with_logits(z, y_sm, reduction="none") * w).mean()

    # Paired Clean-vs-Attacked/Humanized Symmetric KL consistency
    same_g = (group_ids.unsqueeze(1) == group_ids.unsqueeze(0)) & (group_ids.unsqueeze(1) > 0)
    upper = torch.triu(same_g, diagonal=1)
    n_pairs = int(upper.sum().item())
    if n_pairs > 0:
        log_p = F.log_softmax(logits32, dim=-1)
        p = log_p.exp()
        i_idx, j_idx = upper.nonzero(as_tuple=True)
        kl_ij = F.kl_div(log_p[i_idx], p[j_idx].detach(), reduction="batchmean")
        kl_ji = F.kl_div(log_p[j_idx], p[i_idx].detach(), reduction="batchmean")
        l_kl = 0.5 * (kl_ij + kl_ji)
    else:
        l_kl = torch.zeros((), device=logits.device)

    l_kd = torch.zeros((), device=logits.device)
    if teacher_z is not None:
        # Soft-probability KD (T=2.0) + Z-score standardized margin MSE (scale-invariant distillation!)
        p_t = torch.sigmoid(teacher_z / kd_temp)
        l_soft = (F.binary_cross_entropy_with_logits(z / kd_temp, p_t, reduction="none") * w).mean() * (kd_temp ** 2)
        z_std = (z - z.mean()) / (z.std(unbiased=False) + 1e-5)
        t_std = (teacher_z - teacher_z.mean()) / (teacher_z.std(unbiased=False) + 1e-5)
        l_zmse = F.mse_loss(z_std, t_std)
        l_kd = 0.70 * l_soft + 0.30 * l_zmse
        total = (1.0 - kd_weight) * l_bce + kd_weight * l_kd + lam_kl * l_kl
    else:
        total = l_bce + lam_kl * l_kl

    return total, {
        "l_bce": float(l_bce.item()),
        "l_kl": float(l_kl.item()),
        "l_kd": float(l_kd.item()),
        "kl_pairs": n_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, default="")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--fp-weight", type=float, default=2.0)
    parser.add_argument("--lam-kl", type=float, default=0.30)
    parser.add_argument("--kd-weight", type=float, default=0.45)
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

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")

    teacher_z: np.ndarray | None = None
    if args.teacher_dir:
        teacher_z = _precompute_teacher_logits(args.teacher_dir, train_rows, args.max_length, device)

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "classifier_pooling"):
        cfg.classifier_pooling = "mean"

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True
    )
    _clean_reinit_seq_head(model)
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    train_enc = _encode_rows_v2(train_rows, tok, args.max_length, teacher_z=teacher_z)
    val_enc = _encode_rows_v2(val_rows, tok, args.max_length, teacher_z=None)
    n_train, n_val = len(train_enc), len(val_enc)
    del train_rows, val_rows, teacher_z
    gc.collect()

    tr_sampler = GroupLengthBatchSampler(train_enc, batch_size=args.batch_size, paired=True, seed=args.seed)
    va_sampler = GroupLengthBatchSampler(val_enc, batch_size=24, paired=False, seed=args.seed)
    tr_loader = DataLoader(ListDataset(train_enc), batch_sampler=tr_sampler, collate_fn=make_collate_v2(pad_id, has_kd=bool(args.teacher_dir)), num_workers=4, pin_memory=True)
    va_loader = DataLoader(ListDataset(val_enc), batch_sampler=va_sampler, collate_fn=make_collate_v2(pad_id, has_kd=False), num_workers=2, pin_memory=True)

    steps_per_ep = max(1, math.ceil(len(tr_loader) / args.grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = max(120, int(0.10 * total_steps))
    eval_every = max(200, steps_per_ep // 3)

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
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    ema: ModelEMA | None = None

    print(
        f"[train_v2] {args.base_model}: train={n_train:,}, val={n_val:,}, steps={total_steps}, lr={args.lr}, "
        f"fp_w={args.fp_weight}, lam_kl={args.lam_kl}, kd={bool(args.teacher_dir)}",
        flush=True,
    )
    t0 = time.time()
    global_step = 0
    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_z_y: tuple[np.ndarray, np.ndarray] | None = None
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
            y = batch["labels"].to(device, non_blocking=True)
            g = batch["group_ids"].to(device, non_blocking=True)
            tz = batch["teacher_z"].to(device, non_blocking=True) if "teacher_z" in batch else None

            with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                logits = model(input_ids=ids, attention_mask=am).logits
            loss, st = compute_loss_v2(
                logits,
                y,
                g,
                fp_weight=args.fp_weight,
                lam_kl=args.lam_kl,
                teacher_z=tz,
                kd_weight=args.kd_weight,
            )
            for k, v in st.items():
                running[k] += v
            running["loss"] += float(loss.item())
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

                if global_step % 150 == 0 or global_step == 10:
                    avg = {k: round(v / max(1, running_n), 4) for k, v in running.items()}
                    print(f"[{global_step:4d}/{total_steps}] lr={scheduler.get_last_lr()[0]:.2e} gnorm={gnorm:.2f} elapsed={time.time() - t0:.0f}s {avg}", flush=True)
                    running.clear()
                    running_n = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    # Validation selection rewards low FPR + high TPR@5%FPR + AUC!
                    for tag, swap in (("raw", False), ("ema", True)):
                        if swap and ema is None:
                            continue
                        bak = ema.swap_in(model) if swap else None
                        vm, z_v, y_v = evaluate(model, va_loader, device, use_bf16)
                        # v2 selection score explicitly penalizes human FPR@0.50!
                        sel_v2 = round(0.35 * vm["roc_auc"] + 0.35 * vm["tpr_at_5fpr"] + 0.15 * vm["macro_f1"] + 0.15 * (1.0 - vm["fpr_at_050"]), 5)
                        vm["selection_score_v2"] = sel_v2
                        vm["step"] = global_step
                        vm["weights"] = tag
                        val_history.append(vm)
                        print(f"[val {tag.upper()} @ {global_step}] {json.dumps(vm)}", flush=True)
                        if sel_v2 > best_score:
                            best_score = sel_v2
                            best_metrics = dict(vm)
                            best_z_y = (z_v, y_v)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                            print(f"[ckpt] New best {tag.upper()} selection_score_v2={best_score:.5f} saved!", flush=True)
                        if bak is not None:
                            ema.restore(model, bak)

    cal = fit_temperature(best_z_y[0], best_z_y[1]) if best_z_y is not None else {}
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "version": "v2",
        "method": "forensics_v2_low_fpr_humanizer_kl_kd" if args.teacher_dir else "forensics_v2_low_fpr_humanizer_kl",
        "base_model": args.base_model,
        "teacher_dir": args.teacher_dir or None,
        "architecture": "ModernBertForSequenceClassification",
        "id2label": ID2LABEL,
        "fp_weight": args.fp_weight,
        "lam_kl": args.lam_kl,
        "train_examples": n_train,
        "val_examples": n_val,
        "max_length": args.max_length,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "calibration": cal,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train_v2] DONE!", json.dumps({"best_val": best_metrics, "calibration": cal}, indent=2), flush=True)


if __name__ == "__main__":
    main()
