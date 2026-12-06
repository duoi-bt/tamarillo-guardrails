"""Threaded-prefetch fast version of Family #12 v2 Trainer (ZERO /dev/shm usage, 3-4x faster!).

Identical recipe to `train_image_v2.py` (CVPR-2025 B-Free 35% clean / 65% symmetric social-degradation
curriculum, FocalSmoothLoss, online bf16 cross-architecture KD from SigLIP2-384, EMA=0.996, val-only
selection, post-hoc temperature calibration), with two clean zero-shm speedups:
  1. Both student (224px) & teacher (384px) image processors run per-image inside the 8-thread
     ThreadPoolExecutor (PIL & NumPy release the GIL, parallelizing 384px resizing across all cores).
  2. A lightweight background thread + Queue(maxsize=2) prefetches the next 2 collated batches in RAM
     while the A100 executes forward/backward — overlapping CPU preprocessing with GPU compute with
     zero multiprocessing / zero /dev/shm usage.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoImageProcessor, AutoModelForImageClassification, get_cosine_schedule_with_warmup

from train_image_v2 import (
    ID2LABEL,
    LABEL2ID,
    FocalSmoothLoss,
    bfree_forensic_augment,
    evaluate_val,
    fit_calibration,
)

Image.MAX_IMAGE_PIXELS = None


class RawRowDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class ParallelDualCollator:
    def __init__(
        self,
        processor: Any,
        img_size: int,
        is_train: bool,
        teacher_processor: Any | None = None,
        max_workers: int = 8,
    ) -> None:
        self.processor = processor
        self.teacher_processor = teacher_processor
        self.img_size = img_size
        self.is_train = is_train
        self.pool = ThreadPoolExecutor(max_workers=max_workers)

    def _process_one(self, r: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, int]:
        try:
            im = Image.open(r["path"]).convert("RGB")
        except Exception:
            im = Image.new("RGB", (self.img_size, self.img_size), (128, 128, 128))
        if self.is_train:
            rng = random.Random(random.getrandbits(64))
            im = bfree_forensic_augment(im, self.img_size, rng)
        spv = self.processor(images=im, return_tensors="np")["pixel_values"][0]
        tpv = (
            self.teacher_processor(images=im, return_tensors="np")["pixel_values"][0]
            if self.teacher_processor is not None
            else None
        )
        return spv, tpv, int(r["label"])

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        items = list(self.pool.map(self._process_one, batch))
        out: dict[str, torch.Tensor] = {
            "pixel_values": torch.from_numpy(np.stack([x[0] for x in items], axis=0)),
            "labels": torch.tensor([x[2] for x in items], dtype=torch.long),
        }
        if self.teacher_processor is not None:
            out["t_pixel_values"] = torch.from_numpy(np.stack([x[1] for x in items], axis=0))
        return out


def prefetch_batches(loader: DataLoader, max_prefetch: int = 2) -> Iterator[dict[str, torch.Tensor]]:
    """Background thread prefetcher: zero /dev/shm, overlaps CPU batch collation with GPU compute."""
    q: queue.Queue[Any] = queue.Queue(maxsize=max_prefetch)
    sentinel = object()

    def _producer() -> None:
        try:
            for batch in loader:
                q.put(batch)
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(sentinel)

    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, Exception):
            raise item
        yield item
    t.join()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--teacher-dir", type=str, default="")
    ap.add_argument("--kd-weight", type=float, default=0.50)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--samples-per-epoch", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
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

    processor = AutoImageProcessor.from_pretrained(args.backbone)
    model = AutoModelForImageClassification.from_pretrained(
        args.backbone,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    ).to(device)
    _patched_grn_cls: set[type] = set()
    for _mod in model.modules():
        _cls = _mod.__class__
        if _cls.__name__ == "ConvNextV2GRN" and _cls not in _patched_grn_cls:
            def _grn_fast(self, hidden_states):
                x = hidden_states.float()
                gx = torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True)
                nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
                w = self.weight if hasattr(self, "weight") else self.gamma
                b = self.bias if hasattr(self, "bias") else self.beta
                return (w.float() * (x * nx) + b.float() + x).to(hidden_states.dtype)
            _cls.forward = _grn_fast
            _patched_grn_cls.add(_cls)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    teacher_model = None
    teacher_proc = None
    if args.teacher_dir:
        print(f"[kd] Loading teacher from {args.teacher_dir} (bf16, kd_weight={args.kd_weight}, T={args.kd_temp})...", flush=True)
        teacher_proc = AutoImageProcessor.from_pretrained(args.teacher_dir)
        teacher_model = AutoModelForImageClassification.from_pretrained(args.teacher_dir, torch_dtype=torch.bfloat16).to(device).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    print(
        f"[train_v2_fast] {args.backbone} ({n_params:.2f}M) @ {args.img_size}px | "
        f"train={len(train_rows):,}, val={len(val_rows):,} | kd={bool(teacher_model)} | threads={args.num_workers}",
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
        if any(k in name for k in ("classifier", "head")):
            head_params.append(p)
        else:
            body_params.append(p)
    opt = torch.optim.AdamW([
        {"params": body_params, "lr": args.lr, "weight_decay": 0.02},
        {"params": head_params, "lr": args.lr * 5.0, "weight_decay": 0.01},
    ])
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    criterion = FocalSmoothLoss(gamma=1.0, smoothing=0.03)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.996

    best_eer = 1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(prefetch_batches(train_loader, max_prefetch=2), 1):
            pv = batch["pixel_values"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(pixel_values=pv).logits.float()
            sup_loss = criterion(logits, y)
            if teacher_model is not None and args.kd_weight > 0.0:
                tpv = batch["t_pixel_values"].to(device, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_logits = teacher_model(pixel_values=tpv).logits.float()
                T = args.kd_temp
                kl = F.kl_div(F.log_softmax(logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
                s_std = (logits - logits.mean(dim=0, keepdim=True)) / (logits.std(dim=0, keepdim=True) + 1e-4)
                t_std = (t_logits - t_logits.mean(dim=0, keepdim=True)) / (t_logits.std(dim=0, keepdim=True) + 1e-4)
                kd_loss = 0.70 * kl + 0.30 * F.mse_loss(s_std, t_std)
                loss = ((1.0 - args.kd_weight) * sup_loss + args.kd_weight * kd_loss) / args.grad_accum
            else:
                loss = sup_loss / args.grad_accum

            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
            f"  [ep {ep}/{args.epochs}] loss={run_loss/len(train_loader):.4f} | "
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
        "backbone": args.backbone,
        "teacher_dir": args.teacher_dir or None,
        "kd_weight": args.kd_weight if teacher_model is not None else 0.0,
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
