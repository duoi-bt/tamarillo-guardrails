"""768-dim Penultimate Feature + Logit Knowledge Distillation for Compact <=30M Forensic Vision Models.

Supports two canonical Apache-2.0 Transformers.js-native model families:
  1. Standard HF backbones (e.g. `facebook/dinov2-small` at 224px or 336px)
  2. Layer-pruned `ViTForImageClassification` (`model_type="vit"`) transplanted directly from our
     Apache-2.0 `Tamarillo/ai-image-forensics-guard-small` (`SigLIP2-Base-224`, 12L -> 3L `22.0M` or 4L `29.1M`).

Because binary classification logit KD carries only 1 scalar degree of freedom per image, this trainer
registers a forward pre-hook on both student & teacher `.classifier` layers to align the full 768-dim
penultimate forensic representation (Cosine + L2 on normalized projected features, projector discarded at
inference -> ZERO extra inference parameters!) alongside FocalSmooth CE and binary logit KD.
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
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    ViTConfig,
    ViTForImageClassification,
    ViTImageProcessor,
    get_cosine_schedule_with_warmup,
)

from train_image_v2 import (
    ID2LABEL,
    LABEL2ID,
    FocalSmoothLoss,
    evaluate_val,
    fit_calibration,
)
from train_image_v2_fast import ParallelDualCollator, RawRowDataset, prefetch_batches

Image.MAX_IMAGE_PIXELS = None


def build_transplanted_siglip_vit(
    source_siglip_id: str,
    layer_indices: list[int],
    img_size: int = 224,
) -> tuple[ViTForImageClassification, ViTImageProcessor]:
    """Transplant selected encoder layers + patch/pos embeddings + classifier from a SigLIP2-224
    checkpoint into a 100% canonical `ViTForImageClassification` (`model_type="vit"`, native in
    both Python `transformers` and browser `@huggingface/transformers` / Transformers.js!).
    """
    print(f"[transplant] Loading source SigLIP2 checkpoint: {source_siglip_id} (layers={layer_indices})...", flush=True)
    src = AutoModelForImageClassification.from_pretrained(source_siglip_id)
    vc = src.config.vision_config
    assert vc.image_size == img_size, f"Expected img_size={vc.image_size}, got {img_size}"

    cfg = ViTConfig(
        hidden_size=vc.hidden_size,
        num_hidden_layers=len(layer_indices),
        num_attention_heads=vc.num_attention_heads,
        intermediate_size=vc.intermediate_size,
        hidden_act=vc.hidden_act,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        image_size=vc.image_size,
        patch_size=vc.patch_size,
        num_channels=vc.num_channels,
        qkv_bias=True,
        layer_norm_eps=vc.layer_norm_eps,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    dst = ViTForImageClassification(cfg)

    with torch.no_grad():
        sv = src.vision_model
        # 1. Patch embeddings
        dst.vit.embeddings.patch_embeddings.projection.weight.copy_(sv.embeddings.patch_embedding.weight)
        dst.vit.embeddings.patch_embeddings.projection.bias.copy_(sv.embeddings.patch_embedding.bias)

        # 2. Position embeddings (SigLIP has 196 patch positions; ViT has [CLS] + 196)
        pos_w = sv.embeddings.position_embedding.weight  # [196, 768]
        dst.vit.embeddings.position_embeddings[:, 1:, :].copy_(pos_w.unsqueeze(0))
        dst.vit.embeddings.position_embeddings[:, 0:1, :].copy_(pos_w.mean(dim=0, keepdim=True).unsqueeze(0))

        # 3. CLS token initialized from SigLIP MAP probe if available, else small zero-mean
        if hasattr(sv, "head") and hasattr(sv.head, "probe"):
            dst.vit.embeddings.cls_token.copy_(sv.head.probe)
        else:
            nn.init.trunc_normal_(dst.vit.embeddings.cls_token, std=0.02)

        # 4. Selected Transformer encoder layers (exact Pre-LN ViT math match!)
        for dst_i, src_i in enumerate(layer_indices):
            sl = sv.encoder.layers[src_i]
            dl = dst.vit.encoder.layer[dst_i]
            dl.layernorm_before.weight.copy_(sl.layer_norm1.weight)
            dl.layernorm_before.bias.copy_(sl.layer_norm1.bias)
            dl.attention.attention.query.weight.copy_(sl.self_attn.q_proj.weight)
            dl.attention.attention.query.bias.copy_(sl.self_attn.q_proj.bias)
            dl.attention.attention.key.weight.copy_(sl.self_attn.k_proj.weight)
            dl.attention.attention.key.bias.copy_(sl.self_attn.k_proj.bias)
            dl.attention.attention.value.weight.copy_(sl.self_attn.v_proj.weight)
            dl.attention.attention.value.bias.copy_(sl.self_attn.v_proj.bias)
            dl.attention.output.dense.weight.copy_(sl.self_attn.out_proj.weight)
            dl.attention.output.dense.bias.copy_(sl.self_attn.out_proj.bias)
            dl.layernorm_after.weight.copy_(sl.layer_norm2.weight)
            dl.layernorm_after.bias.copy_(sl.layer_norm2.bias)
            dl.intermediate.dense.weight.copy_(sl.mlp.fc1.weight)
            dl.intermediate.dense.bias.copy_(sl.mlp.fc1.bias)
            dl.output.dense.weight.copy_(sl.mlp.fc2.weight)
            dl.output.dense.bias.copy_(sl.mlp.fc2.bias)

        # 5. Final LayerNorm & classifier head
        dst.vit.layernorm.weight.copy_(sv.post_layernorm.weight)
        dst.vit.layernorm.bias.copy_(sv.post_layernorm.bias)
        if hasattr(src, "classifier") and src.classifier.weight.shape == dst.classifier.weight.shape:
            dst.classifier.weight.copy_(src.classifier.weight)
            dst.classifier.bias.copy_(src.classifier.bias)

    del src
    proc = ViTImageProcessor(
        do_resize=True,
        size={"height": img_size, "width": img_size},
        resample=2,
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    return dst, proc


def load_backbone_with_res(backbone: str, img_size: int) -> tuple[nn.Module, Any]:
    """Load an HF image classifier; if ViT and img_size != config.image_size, bicubic-interpolate
    pretrained 2D position embeddings into a native high-res ViTConfig (zero runtime hacks needed!)."""
    processor = AutoImageProcessor.from_pretrained(backbone)
    if hasattr(processor, "size") and isinstance(processor.size, dict):
        if "shortest_edge" in processor.size:
            processor.size = {"shortest_edge": img_size}
        else:
            processor.size = {"height": img_size, "width": img_size}
    if hasattr(processor, "crop_size") and isinstance(processor.crop_size, dict):
        processor.crop_size = {"height": img_size, "width": img_size}

    src = AutoModelForImageClassification.from_pretrained(
        backbone,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    if getattr(src.config, "model_type", "") == "vit" and int(getattr(src.config, "image_size", img_size)) != img_size:
        old_sz = int(src.config.image_size)
        ps = int(src.config.patch_size)
        old_g, new_g = old_sz // ps, img_size // ps
        print(f"[vit-interp] Bicubic interpolating ViT pos_embed {old_sz}px ({old_g}x{old_g}) -> {img_size}px ({new_g}x{new_g})", flush=True)
        cfg = copy.deepcopy(src.config)
        cfg.image_size = img_size
        dst = ViTForImageClassification(cfg)
        sd = {k: v for k, v in src.state_dict().items() if "position_embeddings" not in k}
        dst.load_state_dict(sd, strict=False)
        with torch.no_grad():
            pe = src.vit.embeddings.position_embeddings  # [1, 1 + old_g*old_g, D]
            cls_pe = pe[:, :1, :]
            patch_pe = pe[:, 1:, :].reshape(1, old_g, old_g, -1).permute(0, 3, 1, 2)
            patch_pe_new = F.interpolate(patch_pe, size=(new_g, new_g), mode="bicubic", align_corners=False)
            patch_pe_new = patch_pe_new.permute(0, 2, 3, 1).reshape(1, new_g * new_g, -1)
            dst.vit.embeddings.position_embeddings.copy_(torch.cat([cls_pe, patch_pe_new], dim=1))
        del src
        return dst, processor
    return src, processor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="", help="HF backbone ID (ignored if --transplant-siglip is set)")
    ap.add_argument("--transplant-siglip", type=str, default="", help="Source SigLIP2 repo to transplant into compact ViT")
    ap.add_argument("--layer-indices", type=str, default="0,3,7,11", help="Comma-separated source layers for transplant")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--teacher-dir", type=str, required=True)
    ap.add_argument("--sup-weight", type=float, default=0.35)
    ap.add_argument("--kd-weight", type=float, default=0.35)
    ap.add_argument("--feat-weight", type=float, default=0.30)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    use_bf16 = True
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.transplant_siglip:
        layer_indices = [int(x.strip()) for x in args.layer_indices.split(",") if x.strip()]
        model, processor = build_transplanted_siglip_vit(args.transplant_siglip, layer_indices, img_size=args.img_size)
        model = model.to(device)
        backbone_label = f"siglip2-vit-{len(layer_indices)}L({args.layer_indices})"
    else:
        model, processor = load_backbone_with_res(args.backbone, args.img_size)
        model = model.to(device)
        backbone_label = args.backbone

    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"[fkd] Loading teacher from {args.teacher_dir} (bf16)...", flush=True)
    teacher_proc = AutoImageProcessor.from_pretrained(args.teacher_dir)
    teacher_model = AutoModelForImageClassification.from_pretrained(args.teacher_dir, torch_dtype=torch.bfloat16).to(device).eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    # Determine student & teacher penultimate dims directly from `.classifier`
    s_dim = int(model.classifier.in_features)
    t_dim = int(teacher_model.classifier.in_features)
    feat_proj = nn.Sequential(
        nn.Linear(s_dim, t_dim),
        nn.GELU(),
        nn.Linear(t_dim, t_dim),
    ).to(device)
    print(
        f"[train_fkd] {backbone_label} ({n_params:.2f}M) @ {args.img_size}px | s_dim={s_dim} -> t_dim={t_dim} | "
        f"w=(sup={args.sup_weight}, kd={args.kd_weight}, feat={args.feat_weight}) | epochs={args.epochs}",
        flush=True,
    )

    weights = [float(r.get("weight", 1.0)) for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)

    train_col = ParallelDualCollator(processor, args.img_size, is_train=True, teacher_processor=teacher_proc, max_workers=args.num_workers)
    val_col = ParallelDualCollator(processor, args.img_size, is_train=False, teacher_processor=None, max_workers=args.num_workers)
    train_loader = DataLoader(RawRowDataset(train_rows), batch_size=args.batch_size, sampler=sampler, num_workers=0, collate_fn=train_col, pin_memory=True, drop_last=True)
    val_loader = DataLoader(RawRowDataset(val_rows), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=val_col, pin_memory=True)

    head_params, body_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("classifier", "head", "cls_token")):
            head_params.append(p)
        else:
            body_params.append(p)
    opt = torch.optim.AdamW([
        {"params": body_params, "lr": args.lr, "weight_decay": 0.02},
        {"params": head_params + list(feat_proj.parameters()), "lr": args.lr * 5.0, "weight_decay": 0.01},
    ])
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    criterion = FocalSmoothLoss(gamma=1.0, smoothing=0.03)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.996

    # Register forward pre-hooks AFTER deepcopy so ema_model stays hook-free!
    s_feat_box: list[torch.Tensor] = []
    t_feat_box: list[torch.Tensor] = []

    def _s_hook(_mod, inp):
        s_feat_box.clear()
        s_feat_box.append(inp[0])

    def _t_hook(_mod, inp):
        t_feat_box.clear()
        t_feat_box.append(inp[0])

    s_handle = model.classifier.register_forward_pre_hook(_s_hook)
    t_handle = teacher_model.classifier.register_forward_pre_hook(_t_hook)

    best_eer = 1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        feat_proj.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_feat = 0.0
        for step, batch in enumerate(prefetch_batches(train_loader, max_prefetch=2), 1):
            pv = batch["pixel_values"].to(device, non_blocking=True)
            tpv = batch["t_pixel_values"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(pixel_values=pv).logits.float()
            s_feat = s_feat_box[0].float()

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher_model(pixel_values=tpv).logits.float()
            t_feat = t_feat_box[0].float()

            sup_loss = criterion(logits, y)

            T = args.kd_temp
            kl = F.kl_div(F.log_softmax(logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
            s_std = (logits - logits.mean(dim=0, keepdim=True)) / (logits.std(dim=0, keepdim=True) + 1e-4)
            t_std = (t_logits - t_logits.mean(dim=0, keepdim=True)) / (t_logits.std(dim=0, keepdim=True) + 1e-4)
            kd_loss = 0.70 * kl + 0.30 * F.mse_loss(s_std, t_std)

            s_proj = F.normalize(feat_proj(s_feat), dim=-1)
            t_norm = F.normalize(t_feat, dim=-1)
            feat_loss = (1.0 - (s_proj * t_norm).sum(dim=-1)).mean() + 0.5 * F.mse_loss(s_proj, t_norm)

            loss = (args.sup_weight * sup_loss + args.kd_weight * kd_loss + args.feat_weight * feat_loss) / args.grad_accum
            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum
            run_feat += float(feat_loss.item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(feat_proj.parameters()), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)

        val_eer, val_auc, _, _ = evaluate_val(ema_model, val_loader, device, use_bf16=use_bf16)
        raw_eer, raw_auc, _, _ = evaluate_val(model, val_loader, device, use_bf16=use_bf16)
        use_ema = val_eer <= raw_eer
        cur_eer = val_eer if use_ema else raw_eer
        print(
            f"  [ep {ep}/{args.epochs}] loss={run_loss/len(train_loader):.4f} feat={run_feat/len(train_loader):.4f} | "
            f"ema_val_eer={val_eer*100:.2f}% auc={val_auc:.4f} | raw_val_eer={raw_eer*100:.2f}% auc={raw_auc:.4f} | "
            f"elapsed={(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        if cur_eer < best_eer:
            best_eer = cur_eer
            src_m = ema_model if use_ema else model
            best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
            src_m_cpu = copy.deepcopy(src_m).cpu()
            src_m_cpu.save_pretrained(out_dir, safe_serialization=True)
            processor.save_pretrained(out_dir)

    s_handle.remove()
    t_handle.remove()
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    final_eer, final_auc, val_logits, val_labels = evaluate_val(model, val_loader, device, use_bf16=use_bf16)
    cal = fit_calibration(val_logits, val_labels)
    print(f"[DONE] Best val EER={final_eer*100:.2f}% AUC={final_auc:.4f} | cal={cal}", flush=True)

    model.cpu().save_pretrained(out_dir, safe_serialization=True)
    processor.save_pretrained(out_dir)
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "backbone": backbone_label,
        "transplant_siglip": args.transplant_siglip or None,
        "teacher_dir": args.teacher_dir,
        "params_m": round(n_params, 2),
        "img_size": args.img_size,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "epochs": args.epochs,
        "best_val_eer": round(final_eer, 5),
        "best_val_auc": round(final_auc, 5),
        "train_minutes": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
