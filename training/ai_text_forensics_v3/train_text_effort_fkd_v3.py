#!/usr/bin/env python3
"""Stage-2 ICML-2025 *Effort*-SVD + 1,024-d Penultimate Feature-KD + Logit-KD + Cross-Domain SupCon
Distiller for `Tamarillo/ai-text-forensics-guard-{small-en,tiny-en}` v3!

Distills from our Stage-1 `base-en` v3 Effort-SVD teacher (`ModernBERT-large`, 395.8M, 0.9751 OOD-6 AUC /
0.8846 TPR@5% / 0.9241 Long-Context Tail Stress / 0.8924 RAID Unseen Domains) into:
  - `small-en` v3 (`answerdotai/ModernBERT-base`, 149.6M)
  - `tiny-en` v3 (`jhu-clsp/ettin-encoder-32m`, 32.0M)
Merges all `EffortSVDLinear` layers back into standard `nn.Linear` at save time (zero extra params,
zero latency overhead, 100% standard `ModernBertForSequenceClassification` & ONNX drop-in!).
"""
from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from schema import ID2LABEL, LABEL2ID
from train import GroupLengthBatchSampler, ListDataset, _clean_reinit_seq_head, _load_jsonl, fit_temperature
from train_text_effort_v3 import (
    EffortSVDLinear,
    _encode_rows_v3,
    cross_domain_supcon_loss,
    evaluate_v3,
    inject_modernbert_effort_svd,
    merge_effort_svd_copy,
)
from train_v2_1_fkd import precompute_teacher_logits_and_feats


class FeatureProjector(nn.Module):
    """Discarded training-only 2-layer GELU MLP aligning student penultimate features to 1,024-d teacher space."""

    def __init__(self, s_dim: int, t_dim: int) -> None:
        super().__init__()
        hid = max(s_dim, t_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(s_dim, hid),
            nn.GELU(),
            nn.LayerNorm(hid),
            nn.Linear(hid, t_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_collate_fkd_v3(pad_id: int, teacher_z: np.ndarray, teacher_f: torch.Tensor):
    def _fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        am = torch.zeros((bs, ml), dtype=torch.long)
        y = torch.zeros(bs, dtype=torch.long)
        g = torch.zeros(bs, dtype=torch.long)
        d = torch.zeros(bs, dtype=torch.long)
        ridx = torch.zeros(bs, dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            am[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            y[i] = x["label"]
            g[i] = x["group_id"]
            d[i] = x["domain_id"]
            ridx[i] = x["row_idx"]
        tz = torch.tensor(teacher_z[ridx.numpy()], dtype=torch.float32)
        tf = teacher_f[ridx].float()
        return {
            "input_ids": ids,
            "attention_mask": am,
            "labels": y,
            "group_ids": g,
            "domain_ids": d,
            "teacher_z": tz,
            "teacher_f": tf,
        }

    return _fn


def make_collate_eval(pad_id: int):
    def _fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        am = torch.zeros((bs, ml), dtype=torch.long)
        y = torch.zeros(bs, dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            am[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            y[i] = x["label"]
        return {"input_ids": ids, "attention_mask": am, "labels": y}

    return _fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=str, required=True)
    ap.add_argument("--teacher-dir", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.6e-4)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=5)
    ap.add_argument("--keep-ratio", type=float, default=0.80)
    ap.add_argument("--orth-weight", type=float, default=0.10)
    ap.add_argument("--supcon-weight", type=float, default=0.15)
    ap.add_argument("--fp-weight", type=float, default=1.40)
    ap.add_argument("--lam-kl", type=float, default=0.30)
    ap.add_argument("--kd-weight", type=float, default=0.40)
    ap.add_argument("--feat-weight", type=float, default=0.35)
    ap.add_argument("--jitter-prob", type=float, default=0.12)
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

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")

    # 1. Pre-compute frozen base-en v3 Effort-SVD teacher logits + 1,024-d penultimate features once!
    teacher_z, teacher_f, t_dim = precompute_teacher_logits_and_feats(
        args.teacher_dir, train_rows, args.max_length, device
    )

    # 2. Load student & inject ICML-2025 Effort-SVD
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
    n_wrapped = inject_modernbert_effort_svd(model, keep_ratio=args.keep_ratio, train_layernorms=True)
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    s_dim = int(model.classifier.in_features)
    proj = FeatureProjector(s_dim, t_dim).to(device)
    effort_mods = [m for m in model.modules() if isinstance(m, EffortSVDLinear)]
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[effort_fkd_v3] {args.base_model} (s_dim={s_dim} -> t_dim={t_dim}): wrapped={n_wrapped}, "
        f"trainable={train_p / 1e6:.2f}M / {total_p / 1e6:.2f}M",
        flush=True,
    )

    s_box: list[torch.Tensor] = []

    def _s_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        s_box.clear()
        s_box.append(inp[0])
        return None

    hook_h = model.classifier.register_forward_pre_hook(_s_hook)

    domain_to_id: dict[str, int] = {}
    train_enc = _encode_rows_v3(
        train_rows, tok, args.max_length, domain_to_id, jitter_prob=args.jitter_prob, seed=args.seed
    )
    for idx, x in enumerate(train_enc):
        x["row_idx"] = idx
    val_enc = _encode_rows_v3(val_rows, tok, args.max_length, domain_to_id, jitter_prob=0.0, seed=args.seed + 1)
    n_train, n_val = len(train_enc), len(val_enc)
    del train_rows, val_rows
    gc.collect()

    tr_sampler = GroupLengthBatchSampler(train_enc, batch_size=args.batch_size, paired=True, seed=args.seed)
    val_order = sorted(range(n_val), key=lambda i: val_enc[i]["length"])
    val_enc_sorted = [val_enc[i] for i in val_order]
    val_domains_sorted = [x["domain"] for x in val_enc_sorted]

    tr_loader = DataLoader(
        ListDataset(train_enc),
        batch_sampler=tr_sampler,
        collate_fn=make_collate_fkd_v3(pad_id, teacher_z, teacher_f),
        num_workers=0,
        pin_memory=True,
    )
    va_loader = DataLoader(
        ListDataset(val_enc_sorted),
        batch_size=24,
        shuffle=False,
        collate_fn=make_collate_eval(pad_id),
        num_workers=0,
        pin_memory=True,
    )

    steps_per_ep = max(1, math.ceil(len(tr_loader) / args.grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = max(100, int(0.08 * total_steps))
    eval_every = max(180, steps_per_ep // 3)

    no_decay = ("bias", "norm", "S_res")
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    proj_params = list(proj.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in trainable_named if not any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in trainable_named if any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.0},
            {"params": proj_params, "lr": args.lr * 2.0, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_z_y: tuple[np.ndarray, np.ndarray] | None = None
    val_history: list[dict[str, Any]] = []
    t0 = time.time()
    global_step = 0
    running = defaultdict(float)
    running_n = 0
    kd_temp = 2.0

    model.train()
    proj.train()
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
            d = batch["domain_ids"].to(device, non_blocking=True)
            tz = batch["teacher_z"].to(device, non_blocking=True)
            tf = batch["teacher_f"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                logits = model(input_ids=ids, attention_mask=am).logits.float()

            s_feat = s_box[0].float()
            z = logits[:, 1] - logits[:, 0]
            y_sm = y.float() * 0.975 + 0.0125
            w = torch.where(y == 0, torch.full_like(y_sm, args.fp_weight), torch.ones_like(y_sm))

            # 1. Hard Low-FPR BCE
            l_bce = (F.binary_cross_entropy_with_logits(z, y_sm, reduction="none") * w).mean()

            # 2. Logit-KD (Soft T=2.0 + Z-score Standardized Margin MSE)
            p_t = torch.sigmoid(tz / kd_temp)
            l_soft = (F.binary_cross_entropy_with_logits(z / kd_temp, p_t, reduction="none") * w).mean() * (kd_temp ** 2)
            z_std = (z - z.mean()) / (z.std(unbiased=False) + 1e-5)
            t_std = (tz - tz.mean()) / (tz.std(unbiased=False) + 1e-5)
            l_zmse = F.mse_loss(z_std, t_std)
            l_kd = 0.70 * l_soft + 0.30 * l_zmse

            # 3. 1,024-d Penultimate Feature-KD (Cosine + Normalized L2)
            p_feat = proj(s_feat)
            p_norm = F.normalize(p_feat, dim=-1)
            t_norm = F.normalize(tf, dim=-1)
            l_feat = (1.0 - (p_norm * t_norm).sum(dim=-1)).mean() + 0.5 * F.mse_loss(p_norm, t_norm)

            # 4. Paired Clean-vs-Humanized KL
            same_g = (g.unsqueeze(1) == g.unsqueeze(0)) & (g.unsqueeze(1) > 0)
            upper = torch.triu(same_g, diagonal=1)
            if int(upper.sum().item()) > 0:
                log_p = F.log_softmax(logits, dim=-1)
                p = log_p.exp()
                ii, jj = upper.nonzero(as_tuple=True)
                l_kl = 0.5 * (
                    F.kl_div(log_p[ii], p[jj].detach(), reduction="batchmean")
                    + F.kl_div(log_p[jj], p[ii].detach(), reduction="batchmean")
                )
            else:
                l_kl = torch.zeros((), device=device)

            # 5. Cross-Domain SupCon + Effort-SVD Orthogonality
            l_sc = cross_domain_supcon_loss(s_feat, y, d, temp=0.12)
            l_orth = torch.stack([m.orth_loss() for m in effort_mods]).mean()

            loss = (
                (1.0 - args.kd_weight) * l_bce
                + args.kd_weight * l_kd
                + args.feat_weight * l_feat
                + args.lam_kl * l_kl
                + args.supcon_weight * l_sc
                + args.orth_weight * l_orth
            )
            (loss / args.grad_accum).backward()

            running["bce"] += float(l_bce.item())
            running["kd"] += float(l_kd.item())
            running["feat"] += float(l_feat.item())
            running["sc"] += float(l_sc.item())
            running_n += 1
            accum += 1

            is_last = step_idx == len(tr_loader) - 1
            if accum == args.grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named] + proj_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

                if global_step % 60 == 0 or global_step == 1:
                    elapsed = time.time() - t0
                    print(
                        f"  [ep={ep + 1} step={global_step}/{total_steps}] "
                        f"bce={running['bce'] / max(1, running_n):.4f} "
                        f"kd={running['kd'] / max(1, running_n):.4f} "
                        f"feat={running['feat'] / max(1, running_n):.4f} "
                        f"sc={running['sc'] / max(1, running_n):.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} ({elapsed:.0f}s)",
                        flush=True,
                    )
                    running.clear()
                    running_n = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    vm, vz, vy = evaluate_v3(model, va_loader, val_domains_sorted, device, use_bf16)
                    score = 0.35 * vm["roc_auc"] + 0.30 * vm["tpr_at_5fpr"] + 0.25 * vm["worst_dom_auc"] + 0.10 * vm["macro_f1"]
                    vm["step"] = global_step
                    vm["val_score"] = round(score, 5)
                    val_history.append(vm)
                    print(
                        f"  [VAL step={global_step}] auc={vm['roc_auc']:.4f} tpr5={vm['tpr_at_5fpr']:.4f} "
                        f"worst_dom={vm['worst_dom_auc']:.4f} fpr050={vm['fpr_at_050']:.4f} score={score:.5f}",
                        flush=True,
                    )
                    if score > best_score:
                        best_score = score
                        best_metrics = vm
                        best_z_y = (vz, vy)
                        hook_h.remove()
                        merged = merge_effort_svd_copy(model)
                        merged.save_pretrained(out_dir, safe_serialization=True)
                        tok.save_pretrained(out_dir)
                        del merged
                        hook_h = model.classifier.register_forward_pre_hook(_s_hook)
                        print(f"    -> SAVED NEW BEST ZERO-OVERHEAD MERGED CKPT (score={score:.5f})", flush=True)
                    model.train()
                    proj.train()

    hook_h.remove()
    cal: dict[str, Any] = {}
    if best_z_y is not None:
        vz, vy = best_z_y
        cal = fit_temperature(vz, vy)
        (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    summary = {
        "version": "v3_effort_svd_1024d_fkd",
        "base_model": args.base_model,
        "teacher_dir": args.teacher_dir,
        "keep_ratio": args.keep_ratio,
        "orth_weight": args.orth_weight,
        "supcon_weight": args.supcon_weight,
        "fp_weight": args.fp_weight,
        "kd_weight": args.kd_weight,
        "feat_weight": args.feat_weight,
        "jitter_prob": args.jitter_prob,
        "best_val": best_metrics,
        "calibration": cal,
        "val_history": val_history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[effort_fkd_v3] DONE in {summary['elapsed_s']}s. Best val={best_metrics}", flush=True)


if __name__ == "__main__":
    main()
