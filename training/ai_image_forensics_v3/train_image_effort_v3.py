#!/usr/bin/env python3
"""ICML-2025 *Effort* (Orthogonal Subspace Decomposition) Trainer for `Tamarillo/ai-image-forensics-guard` v3!

Key Innovation (Effort — Yan et al., ICML 2025 Spotlight):
  - Full fine-tuning of vision foundation models on AI-generated images suffers from the "asymmetry phenomenon",
    corrupting principal semantic directions and overfitting to training generators (weakening transfer to unseen
    frontier generators like GPT-Image-1, Nano-Banana, Midjourney-7, OpenFake).
  - For every self-attention linear projection (`q_proj`, `k_proj`, `v_proj`, `out_proj`), we compute its exact
    SVD `W = U Σ V^T`, FREEZE the top `keep_ratio` (e.g., 85%) principal semantic singular components, and train
    ONLY the orthogonal residual forgery subspace `(U_res, S_res, Vh_res)` with exact orthogonality regularization:
      L_orth = ||U_res^T U_main||_F^2 + ||Vh_res Vh_main^T||_F^2
    and singular-value stability regularization, while freezing MLPs & patch embeddings!
  - At checkpoint save time, we EXACTLY MERGE `W_merged = W_frozen + U_res @ diag(S_res) @ Vh_res` back into
    standard `nn.Linear` weights -> ZERO extra parameters, ZERO inference overhead, 100% drop-in HF / ONNX /
    Transformers.js compatibility!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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

from train_image_v2 import (
    ID2LABEL,
    LABEL2ID,
    FocalSmoothLoss,
    ForensicImageDataset,
    ThreadedImageCollator,
    evaluate_val,
    fit_calibration,
)

Image.MAX_IMAGE_PIXELS = None
ATTN_LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "out_proj", "query", "key", "value")


class EffortSVDLinear(nn.Module):
    """Exact ICML-2025 Effort Orthogonal Subspace Linear Layer (zero-overhead mergeable back to nn.Linear)."""

    def __init__(self, orig_linear: nn.Linear, keep_ratio: float = 0.85) -> None:
        super().__init__()
        w = orig_linear.weight.detach().float()
        out_f, in_f = w.shape
        rank = min(out_f, in_f)
        r_keep = max(1, min(rank - 8, int(round(rank * keep_ratio))))

        U, S, Vh = torch.linalg.svd(w, full_matrices=False)
        U_main = U[:, :r_keep].contiguous()
        S_main = S[:r_keep].contiguous()
        Vh_main = Vh[:r_keep, :].contiguous()
        W_frozen = (U_main * S_main.unsqueeze(0)) @ Vh_main

        self.register_buffer("W_frozen", W_frozen)
        self.register_buffer("U_main", U_main)
        self.register_buffer("Vh_main", Vh_main)
        self.register_buffer("S_res_init", S[r_keep:].contiguous())

        self.U_res = nn.Parameter(U[:, r_keep:].contiguous().clone())
        self.S_res = nn.Parameter(S[r_keep:].contiguous().clone())
        self.Vh_res = nn.Parameter(Vh[r_keep:, :].contiguous().clone())

        if orig_linear.bias is not None:
            self.bias = nn.Parameter(orig_linear.bias.detach().float().clone())
        else:
            self.bias = None

        self.in_features = in_f
        self.out_features = out_f
        self.r_keep = r_keep
        self.r_res = rank - r_keep

    def merged_weight(self) -> torch.Tensor:
        return self.W_frozen + (self.U_res * self.S_res.unsqueeze(0)) @ self.Vh_res

    def orth_loss(self) -> torch.Tensor:
        # Exact Effort orthogonality penalty + residual singular-value stability
        u_pen = torch.mean((self.U_res.T @ self.U_main).pow(2))
        v_pen = torch.mean((self.Vh_res @ self.Vh_main.T).pow(2))
        # Unit-norm column/row constraint on U_res and Vh_res
        eye = torch.eye(self.r_res, device=self.U_res.device, dtype=self.U_res.dtype)
        u_iso = torch.mean((self.U_res.T @ self.U_res - eye).pow(2))
        v_iso = torch.mean((self.Vh_res @ self.Vh_res.T - eye).pow(2))
        s_pen = torch.mean((self.S_res - self.S_res_init).pow(2))
        return u_pen + v_pen + 0.25 * (u_iso + v_iso) + 0.1 * s_pen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.merged_weight().to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def to_standard_linear(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=(self.bias is not None))
        with torch.no_grad():
            lin.weight.copy_(self.merged_weight().detach().cpu().float())
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.detach().cpu().float())
        return lin


def inject_effort_svd(model: nn.Module, keep_ratio: float = 0.85, train_layernorms: bool = True) -> int:
    """Freeze full backbone, replace self-attention projections with EffortSVDLinear, keep classifier trainable."""
    for p in model.parameters():
        p.requires_grad_(False)

    n_wrapped = 0
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child_name in ATTN_LINEAR_NAMES:
                # Skip classifier/head projections; only wrap encoder attention layers
                if "classifier" in parent_name or "head" in parent_name:
                    continue
                if min(child.in_features, child.out_features) < 64:
                    continue
                setattr(parent, child_name, EffortSVDLinear(child, keep_ratio=keep_ratio))
                n_wrapped += 1

    # Always keep classifier head, MAP pooling probe/head, and optionally LayerNorms trainable
    for name, p in model.named_parameters():
        if any(k in name for k in ("classifier", ".head.", "post_layernorm")):
            p.requires_grad_(True)
        elif train_layernorms and ("layer_norm" in name or "layernorm" in name):
            p.requires_grad_(True)

    assert n_wrapped >= 24, f"Expected >=24 wrapped attention projections, got {n_wrapped}!"
    return n_wrapped


def merge_effort_svd_copy(model: nn.Module) -> nn.Module:
    """Return a clean CPU copy with every EffortSVDLinear merged back into standard nn.Linear."""
    m_cpu = copy.deepcopy(model).cpu().eval()
    for parent in list(m_cpu.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, EffortSVDLinear):
                setattr(parent, child_name, child.to_standard_linear())
    return m_cpu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, required=True)
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--keep-ratio", type=float, default=0.85)
    ap.add_argument("--orth-weight", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--samples-per-epoch", type=int, default=56000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    torch.multiprocessing.set_sharing_strategy("file_system")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    processor = AutoImageProcessor.from_pretrained(args.backbone)
    model = AutoModelForImageClassification.from_pretrained(
        args.backbone,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    n_wrapped = inject_effort_svd(model, keep_ratio=args.keep_ratio, train_layernorms=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass
    model.to(device)

    tot_p = sum(p.numel() for p in model.parameters()) / 1e6
    trn_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    effort_mods = [m for m in model.modules() if isinstance(m, EffortSVDLinear)]
    print(
        f"[effort_v3] {args.backbone} @ {args.img_size}px | wrapped={n_wrapped} layers | "
        f"trainable={trn_p:.2f}M / {tot_p:.2f}M (keep_ratio={args.keep_ratio}) | "
        f"train={len(train_rows):,} (spe={args.samples_per_epoch:,}) val={len(val_rows):,}",
        flush=True,
    )

    weights = [float(r.get("weight", 1.0)) for r in train_rows]
    n_spe = args.samples_per_epoch if args.samples_per_epoch > 0 else len(train_rows)
    sampler = WeightedRandomSampler(weights, num_samples=n_spe, replacement=True)

    train_col = ThreadedImageCollator(processor, args.img_size, is_train=True, max_workers=8)
    val_col = ThreadedImageCollator(processor, args.img_size, is_train=False, max_workers=8)
    train_loader = DataLoader(ForensicImageDataset(train_rows), batch_size=args.batch_size, sampler=sampler, num_workers=0, collate_fn=train_col, pin_memory=True, drop_last=True)
    val_loader = DataLoader(ForensicImageDataset(val_rows), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=val_col, pin_memory=True)

    head_params, svd_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("classifier", ".head.")):
            head_params.append(p)
        else:
            svd_params.append(p)

    opt = torch.optim.AdamW([
        {"params": svd_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": head_params, "lr": args.lr * 3.0, "weight_decay": 0.01},
    ])
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    criterion = FocalSmoothLoss(gamma=1.0, smoothing=0.03)

    best_eer = 1.0
    best_merged: nn.Module | None = None
    best_val_logits = None
    best_val_labels = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        run_sup, run_orth = 0.0, 0.0
        for step, batch in enumerate(train_loader, 1):
            pv = batch["pixel_values"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=pv).logits.float()
            sup_loss = criterion(logits, y)
            orth_loss = sum(m.orth_loss() for m in effort_mods) / max(1, len(effort_mods))
            loss = (sup_loss + args.orth_weight * orth_loss) / args.grad_accum
            loss.backward()
            run_sup += float(sup_loss.item())
            run_orth += float(orth_loss.item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

            if step % 250 == 0 or step == len(train_loader):
                print(
                    f"[effort_v3 ep={ep}/{args.epochs} step={step}/{len(train_loader)}] "
                    f"sup={run_sup/step:.4f} orth={run_orth/step:.5f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

        eer, auc, v_logits, v_labels = evaluate_val(model, val_loader, device, use_bf16=True)
        print(f"[effort_v3 ep={ep} VAL] EER={eer*100:.2f}% | AUC={auc:.4f}", flush=True)
        if eer < best_eer:
            best_eer = eer
            best_val_logits = v_logits
            best_val_labels = v_labels
            best_merged = merge_effort_svd_copy(model)
            best_merged.save_pretrained(str(out_dir), safe_serialization=True)
            processor.save_pretrained(str(out_dir))
            print(f"[effort_v3] Saved MERGED standard checkpoint -> {out_dir} (EER={eer*100:.2f}%)", flush=True)

    cal = fit_calibration(best_val_logits, best_val_labels)
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    n_final = round(sum(p.numel() for p in best_merged.parameters()) / 1e6, 2) if best_merged is not None else round(tot_p, 2)
    summary = {
        "backbone": args.backbone,
        "method": "ICML-2025 Effort SVD Orthogonal Subspace Decomposition (zero-overhead merged)",
        "keep_ratio": args.keep_ratio,
        "orth_weight": args.orth_weight,
        "wrapped_layers": n_wrapped,
        "trainable_params_m": round(trn_p, 2),
        "merged_params_m": n_final,
        "img_size": args.img_size,
        "epochs": args.epochs,
        "samples_per_epoch": n_spe,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_eer": round(best_eer, 5),
        "calibration": cal,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[effort_v3] COMPLETE! {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
