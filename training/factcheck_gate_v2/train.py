"""Training script for Tamarillo/factcheck-gate-guard (Family #8).

Standard ModernBertForSequenceClassification (0=NO_FACT_CHECK_NEEDED, 1=FACT_CHECK_NEEDED),
zero trust_remote_code, zero PEFT required, trained at max_length=2048 (native RoPE 8,192).
Supports:
  - Mild asymmetric missed-fact-check weighting (fn_weight=1.15) + label smoothing (0.03)
  - Optional soft teacher probability mixing on rubric-labeled chat prompts (soft_alpha=0.25)
  - EMA (decay=0.996) + strict validation selection (0.40*ROC-AUC + 0.35*Macro-F1 + 0.25*TPR@5%FPR)
  - Validation-only temperature scaling & operating thresholds (calibration.json)
"""

from __future__ import annotations

import argparse
import contextlib
import copy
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
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class PromptDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class Collator:
    def __init__(self, tok: Any, max_length: int) -> None:
        self.tok = tok
        self.max_length = max_length

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = self.tok(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        labels = torch.tensor([int(b["label"]) for b in batch], dtype=torch.long)
        soft_p = torch.tensor([float(b.get("teacher_p", b["label"])) for b in batch], dtype=torch.float32)
        has_soft = torch.tensor([1.0 if "teacher_p" in b else 0.0 for b in batch], dtype=torch.float32)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "soft_p": soft_p,
            "has_soft": has_soft,
        }


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def swap_in(self, model: nn.Module) -> dict[str, torch.Tensor]:
        bak = {}
        sd = model.state_dict()
        for k, sv in self.shadow.items():
            bak[k] = sd[k].detach().clone()
            sd[k].copy_(sv.to(sd[k].dtype))
        return bak

    def restore(self, model: nn.Module, bak: dict[str, torch.Tensor]) -> None:
        sd = model.state_dict()
        for k, v in bak.items():
            sd[k].copy_(v)


def tpr_at_fpr(y: np.ndarray, p: np.ndarray, target: float) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(y, p)
    idxs = np.where(fpr <= target)[0]
    if len(idxs) == 0:
        return 0.0, 1.0
    bi = int(idxs[-1])
    return float(tpr[bi]), float(thr[bi])


def thr_for_recall(y: np.ndarray, p: np.ndarray, target_tpr: float) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(y, p)
    idxs = np.where(tpr >= target_tpr)[0]
    if len(idxs) == 0:
        return 0.0, 1.0
    bi = int(idxs[0])
    return float(fpr[bi]), float(thr[bi])


def compute_ece_brier(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p < b1 if b1 < 1.0 else p <= b1)
        if np.any(m):
            ece += (m.sum() / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece), brier


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    soft_p: torch.Tensor,
    has_soft: torch.Tensor,
    fn_weight: float = 1.15,
    soft_alpha: float = 0.25,
) -> torch.Tensor:
    logits32 = logits.float()
    z = logits32[:, 1] - logits32[:, 0]
    y = labels.float()
    y_hard = y * 0.97 + 0.015
    y_tgt = torch.where(has_soft > 0.5, (1.0 - soft_alpha) * y_hard + soft_alpha * soft_p.clamp(0.01, 0.99), y_hard)
    w = torch.where(labels == 1, torch.full_like(y, fn_weight), torch.ones_like(y))
    return (F.binary_cross_entropy_with_logits(z, y_tgt, reduction="none") * w).mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, use_bf16: bool) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    all_z, all_y = [], []
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        am = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=dtype) if device == "cuda" else contextlib.nullcontext():
            logits = model(input_ids=ids, attention_mask=am).logits.float()
        all_z.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        all_y.append(batch["labels"].numpy())
    z_np = np.concatenate(all_z, axis=0)
    y_np = np.concatenate(all_y, axis=0).astype(int)
    p_np = 1.0 / (1.0 + np.exp(-np.clip(z_np, -40.0, 40.0)))
    pred = (p_np >= 0.5).astype(int)
    auc = float(roc_auc_score(y_np, p_np))
    mf1 = float(f1_score(y_np, pred, average="macro", zero_division=0))
    t5, thr5 = tpr_at_fpr(y_np, p_np, 0.05)
    fpr95, thr95 = thr_for_recall(y_np, p_np, 0.95)
    ece, brier = compute_ece_brier(y_np, p_np)
    sel = 0.40 * auc + 0.35 * mf1 + 0.25 * t5
    model.train()
    return {
        "roc_auc": round(auc, 5),
        "macro_f1": round(mf1, 5),
        "tpr_at_5fpr": round(t5, 5),
        "fpr_at_95tpr": round(fpr95, 5),
        "thr_5fpr": round(thr5, 5),
        "thr_95tpr": round(thr95, 5),
        "ece": round(ece, 5),
        "brier": round(brier, 5),
        "selection_score": round(sel, 5),
    }, z_np, y_np


def fit_temperature(z_np: np.ndarray, y_np: np.ndarray) -> dict[str, float]:
    zt = torch.tensor(z_np, dtype=torch.float32)
    yt = torch.tensor(y_np, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.2, max_iter=50)

    def _closure():
        opt.zero_grad()
        T = torch.exp(log_t).clamp(0.1, 10.0)
        loss = F.binary_cross_entropy_with_logits(zt / T, yt)
        loss.backward()
        return loss

    opt.step(_closure)
    T_opt = float(torch.exp(log_t).clamp(0.1, 10.0).item())
    p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_np, -40.0, 40.0)))
    _, raw_thr5 = tpr_at_fpr(y_np, p_raw, 0.05)
    _, raw_thr95 = thr_for_recall(y_np, p_raw, 0.95)
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_np / T_opt, -40.0, 40.0)))
    ece_c, brier_c = compute_ece_brier(y_np, p_cal)
    t5, thr5 = tpr_at_fpr(y_np, p_cal, 0.05)
    fpr95, thr95 = thr_for_recall(y_np, p_cal, 0.95)
    return {
        "temperature": round(T_opt, 4),
        "calibrated_ece": round(ece_c, 5),
        "calibrated_brier": round(brier_c, 5),
        "thr_5fpr_val": round(raw_thr5, 5),
        "thr_95tpr_val": round(raw_thr95, 5),
        "calibrated_thr_5fpr": round(thr5, 5),
        "calibrated_thr_95tpr": round(thr95, 5),
        "val_tpr_at_5fpr": round(t5, 5),
        "val_fpr_at_95tpr": round(fpr95, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--fn-weight", type=float, default=1.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(Path(args.data_dir) / "train.jsonl")
    val_rows = load_jsonl(Path(args.data_dir) / "val.jsonl")

    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "classifier_pooling"):
        cfg.classifier_pooling = "mean"
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=cfg, ignore_mismatched_sizes=True, attn_implementation="eager"
    )
    # Clean head re-init
    for name, mod in model.named_modules():
        if any(k in name for k in ("classifier", "head.dense", "head.norm")):
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    col = Collator(tok, args.max_length)
    tr_loader = DataLoader(PromptDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=col, num_workers=2, pin_memory=True)
    va_loader = DataLoader(PromptDataset(val_rows), batch_size=max(16, args.batch_size), shuffle=False, collate_fn=col, num_workers=2, pin_memory=True)

    steps_per_ep = math.ceil(len(tr_loader) / args.grad_accum)
    total_steps = max(10, int(round(steps_per_ep * args.epochs)))
    warmup_steps = max(10, int(0.08 * total_steps))
    eval_every = max(40, total_steps // 6)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ],
        lr=args.lr,
        eps=1e-8,
    )
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    ema: ModelEMA | None = None

    print(f"[train] {args.base_model}: train={len(train_rows):,}, val={len(val_rows):,}, steps={total_steps}, lr={args.lr}, max_len={args.max_length}", flush=True)
    t0 = time.time()
    global_step = 0
    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_z_y: tuple[np.ndarray, np.ndarray] | None = None
    val_history: list[dict[str, Any]] = []
    running_loss, running_n = 0.0, 0
    model.train()
    opt.zero_grad(set_to_none=True)

    for _ep in range(int(math.ceil(args.epochs))):
        accum = 0
        for step_idx, batch in enumerate(tr_loader):
            if global_step >= total_steps:
                break
            ids = batch["input_ids"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            sp = batch["soft_p"].to(device, non_blocking=True)
            hs = batch["has_soft"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                logits = model(input_ids=ids, attention_mask=am).logits
            loss = compute_loss(logits, y, sp, hs, fn_weight=args.fn_weight)
            running_loss += float(loss.item())
            running_n += 1
            (loss / args.grad_accum).backward()
            accum += 1

            if accum == args.grad_accum or (step_idx + 1 == len(tr_loader)):
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

                if global_step == warmup_steps:
                    ema = ModelEMA(model, decay=0.996)
                elif ema is not None:
                    ema.update(model)

                if global_step % 100 == 0 or global_step == 10:
                    print(f"[{global_step:4d}/{total_steps}] lr={sched.get_last_lr()[0]:.2e} gnorm={gnorm:.2f} loss={running_loss / max(1, running_n):.4f} elapsed={time.time() - t0:.0f}s", flush=True)
                    running_loss, running_n = 0.0, 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    vm, zr, yr = evaluate(model, va_loader, device, use_bf16)
                    vm["step"], vm["weights"] = global_step, "raw"
                    val_history.append(vm)
                    print(f"[val RAW @ {global_step}] {json.dumps(vm)}", flush=True)
                    if vm["selection_score"] > best_score:
                        best_score, best_metrics, best_z_y = vm["selection_score"], dict(vm), (zr, yr)
                        model.save_pretrained(str(out_dir), safe_serialization=True)
                        tok.save_pretrained(str(out_dir))
                        print(f"[ckpt] New best RAW selection_score={best_score:.5f}", flush=True)
                    if ema is not None:
                        bak = ema.swap_in(model)
                        vme, ze, ye = evaluate(model, va_loader, device, use_bf16)
                        vme["step"], vme["weights"] = global_step, "ema"
                        val_history.append(vme)
                        print(f"[val EMA @ {global_step}] {json.dumps(vme)}", flush=True)
                        if vme["selection_score"] > best_score:
                            best_score, best_metrics, best_z_y = vme["selection_score"], dict(vme), (ze, ye)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                            print(f"[ckpt] New best EMA selection_score={best_score:.5f}", flush=True)
                        ema.restore(model, bak)

    cal = fit_temperature(best_z_y[0], best_z_y[1]) if best_z_y is not None else {}
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "method": "factcheck_gate_consensus_soft_bce_ema",
        "base_model": args.base_model,
        "architecture": "ModernBertForSequenceClassification",
        "id2label": ID2LABEL,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "max_length": args.max_length,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "calibration": cal,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train] DONE!", json.dumps({"best_val": best_metrics, "calibration": cal}, indent=2), flush=True)


if __name__ == "__main__":
    main()
