#!/usr/bin/env python3
"""ICML-2025 *Effort*-SVD + 1,024-d Penultimate Feature-KD + Logit-KD Distiller for `Tamarillo/ai-image-forensics-guard` v3!
Distills from our `316M` Apache-2.0 `Effort-SVD SigLIP2-Large-384` teacher (`18.19%` 4Z EER / `0.8899` AUC / `11.65%` CommFor)
into ALL 3 live drop-in tiers:
  - `base`  v3 (`93.2M` Effort-SVD SigLIP2-Base-384 + 1,024-d Feature-KD + Logit-KD -> zero-overhead merged!)
  - `small` v3 (`92.9M` Effort-SVD SigLIP2-Base-224 + 1,024-d Feature-KD + Logit-KD -> zero-overhead merged!)
  - `tiny`  v3 (`21.8M` ViT-Small-384 + 1,024-d Feature-KD + Logit-KD on full 80K 86-generator corpus!)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoImageProcessor, AutoModelForImageClassification, get_cosine_schedule_with_warmup

from train_image_effort_v3 import EffortSVDLinear, inject_effort_svd, merge_effort_svd_copy
from train_image_fkd import load_backbone_with_res
from train_image_v2 import ID2LABEL, LABEL2ID, FocalSmoothLoss, evaluate_val, fit_calibration
from train_image_v2_fast import ParallelDualCollator, RawRowDataset, prefetch_batches

Image.MAX_IMAGE_PIXELS = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, required=True)
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--teacher-dir", type=str, required=True)
    ap.add_argument("--use-effort", action="store_true")
    ap.add_argument("--keep-ratio", type=float, default=0.80)
    ap.add_argument("--orth-weight", type=float, default=0.15)
    ap.add_argument("--sup-weight", type=float, default=0.30)
    ap.add_argument("--kd-weight", type=float, default=0.35)
    ap.add_argument("--feat-weight", type=float, default=0.35)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    model, processor = load_backbone_with_res(args.backbone, args.img_size)
    n_wrapped = 0
    if args.use_effort:
        n_wrapped = inject_effort_svd(model, keep_ratio=args.keep_ratio, train_layernorms=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass
    model = model.to(device)
    effort_mods = [m for m in model.modules() if isinstance(m, EffortSVDLinear)]

    print(f"[effort_fkd_v3] Loading 316M Effort-SVD teacher from {args.teacher_dir} (bf16)...", flush=True)
    teacher_proc = AutoImageProcessor.from_pretrained(args.teacher_dir)
    teacher_model = AutoModelForImageClassification.from_pretrained(args.teacher_dir, torch_dtype=torch.bfloat16).to(device).eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    s_dim = int(model.classifier.in_features)
    t_dim = int(teacher_model.classifier.in_features)
    feat_proj = nn.Sequential(
        nn.Linear(s_dim, t_dim),
        nn.GELU(),
        nn.LayerNorm(t_dim),
        nn.Linear(t_dim, t_dim),
    ).to(device)

    tot_p = sum(p.numel() for p in model.parameters()) / 1e6
    trn_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(
        f"[effort_fkd_v3] {args.backbone} @ {args.img_size}px | effort={args.use_effort} (wrapped={n_wrapped}) | "
        f"trainable={trn_p:.2f}M/{tot_p:.2f}M | s_dim={s_dim}->t_dim={t_dim} | spe={args.samples_per_epoch:,}",
        flush=True,
    )

    weights = [float(r.get("weight", 1.0)) for r in train_rows]
    n_spe = args.samples_per_epoch if args.samples_per_epoch > 0 else len(train_rows)
    sampler = WeightedRandomSampler(weights, num_samples=n_spe, replacement=True)

    train_col = ParallelDualCollator(processor, args.img_size, is_train=True, teacher_processor=teacher_proc, max_workers=args.num_workers)
    val_col = ParallelDualCollator(processor, args.img_size, is_train=False, teacher_processor=None, max_workers=args.num_workers)
    train_loader = DataLoader(RawRowDataset(train_rows), batch_size=args.batch_size, sampler=sampler, num_workers=0, collate_fn=train_col, pin_memory=True, drop_last=True)
    val_loader = DataLoader(RawRowDataset(val_rows), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=val_col, pin_memory=True)

    head_params, body_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("classifier", ".head.", "cls_token")):
            head_params.append(p)
        else:
            body_params.append(p)

    opt = torch.optim.AdamW([
        {"params": body_params, "lr": args.lr, "weight_decay": 0.015},
        {"params": head_params + list(feat_proj.parameters()), "lr": args.lr * 3.0, "weight_decay": 0.01},
    ])
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    criterion = FocalSmoothLoss(gamma=1.0, smoothing=0.03)

    ema_model = None
    if not args.use_effort:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    s_feat_box: list[torch.Tensor] = []
    t_feat_box: list[torch.Tensor] = []

    def _s_hook(_m, inp):
        s_feat_box.clear()
        s_feat_box.append(inp[0])

    def _t_hook(_m, inp):
        t_feat_box.clear()
        t_feat_box.append(inp[0])

    s_handle = model.classifier.register_forward_pre_hook(_s_hook)
    t_handle = teacher_model.classifier.register_forward_pre_hook(_t_hook)

    best_eer = 1.0
    best_val_logits, best_val_labels = None, None
    best_params_m = round(tot_p, 2)
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train(); feat_proj.train()
        opt.zero_grad(set_to_none=True)
        run_loss, run_feat = 0.0, 0.0
        for step, batch in enumerate(prefetch_batches(train_loader, max_prefetch=2), 1):
            pv = batch["pixel_values"].to(device, non_blocking=True)
            tpv = batch["t_pixel_values"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher_model(pixel_values=tpv).logits.float()
                t_feat = t_feat_box[0].float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = model(pixel_values=pv).logits.float()
                s_feat = s_feat_box[0].float()

            sup_loss = criterion(s_logits, y)
            T = args.kd_temp
            kl = F.kl_div(F.log_softmax(s_logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
            s_std = (s_logits - s_logits.mean(dim=0, keepdim=True)) / (s_logits.std(dim=0, keepdim=True) + 1e-4)
            t_std = (t_logits - t_logits.mean(dim=0, keepdim=True)) / (t_logits.std(dim=0, keepdim=True) + 1e-4)
            kd_loss = 0.70 * kl + 0.30 * F.mse_loss(s_std, t_std)

            p_feat = feat_proj(s_feat)
            p_norm = F.normalize(p_feat, dim=-1)
            t_norm = F.normalize(t_feat, dim=-1)
            feat_loss = (1.0 - (p_norm * t_norm).sum(dim=-1)).mean() + 0.5 * F.mse_loss(p_norm, t_norm)

            loss = args.sup_weight * sup_loss + args.kd_weight * kd_loss + args.feat_weight * feat_loss
            if effort_mods:
                orth_loss = sum(m.orth_loss() for m in effort_mods) / len(effort_mods)
                loss = loss + args.orth_weight * orth_loss
            (loss / args.grad_accum).backward()
            run_loss += float(loss.item())
            run_feat += float(feat_loss.item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(feat_proj.parameters()), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                if ema_model is not None:
                    with torch.no_grad():
                        for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                            p_ema.mul_(0.996).add_(p_cur, alpha=0.004)

            if step % 250 == 0 or step == len(train_loader):
                print(
                    f"[effort_fkd_v3 ep={ep}/{args.epochs} step={step}/{len(train_loader)}] "
                    f"loss={run_loss/step:.4f} feat={run_feat/step:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

        candidates = [("raw", model)] + ([("ema", ema_model)] if ema_model is not None else [])
        for tag, cand in candidates:
            eer, auc, v_logits, v_labels = evaluate_val(cand, val_loader, device, use_bf16=True)
            print(f"[effort_fkd_v3 ep={ep} {tag} VAL] EER={eer*100:.2f}% | AUC={auc:.4f}", flush=True)
            if eer < best_eer:
                best_eer = eer
                best_val_logits, best_val_labels = v_logits, v_labels
                s_handle.remove()
                to_save = merge_effort_svd_copy(cand) if args.use_effort else copy.deepcopy(cand).cpu().eval()
                to_save.save_pretrained(str(out_dir), safe_serialization=True)
                processor.save_pretrained(str(out_dir))
                best_params_m = round(sum(p.numel() for p in to_save.parameters()) / 1e6, 2)
                del to_save
                s_handle = model.classifier.register_forward_pre_hook(_s_hook)
                print(f"[effort_fkd_v3] Saved best ({tag}) -> {out_dir} (EER={eer*100:.2f}%, {best_params_m}M)", flush=True)

    s_handle.remove(); t_handle.remove()
    cal = fit_calibration(best_val_logits, best_val_labels)
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "backbone": args.backbone,
        "method": ("ICML-2025 Effort-SVD + 1024-d Feature-KD + Logit-KD" if args.use_effort else "1024-d Feature-KD + Logit-KD (from 316M Effort-SVD teacher)"),
        "teacher_dir": "internal 316M Effort-SVD SigLIP2-Large-384 (18.19% 4Z EER)",
        "use_effort": args.use_effort,
        "keep_ratio": args.keep_ratio if args.use_effort else None,
        "merged_params_m": best_params_m,
        "img_size": args.img_size,
        "epochs": args.epochs,
        "samples_per_epoch": n_spe,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_eer": round(best_eer, 5),
        "calibration": cal,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[effort_fkd_v3] COMPLETE! {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
