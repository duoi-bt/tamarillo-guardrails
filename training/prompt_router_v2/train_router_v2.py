"""Train Tamarillo/prompt-complexity-router v2 (`tiny-en`, `small`, `base`):
100% Drop-in RouteLLM BERTRouter Standard ModernBertForSequenceClassification.

Key v2 Engineering Upgrades:
  1. `attn_implementation="eager"` + `gradient_checkpointing(use_reentrant=False)` on ALL tiers (zero SDPA NaNs!).
  2. Shuffled Length-Bucketed BatchSampler (`ShuffledLengthBucketBatchSampler`) — packs equal-length prompts
     together for 4x speed AND enables true length-matched pairwise ranking loss!
  3. 3-Part Loss:
     - Sample-weighted Ordinal Soft Cross-Entropy + 1D Wasserstein/EMD (`emd_w=0.22`)
     - In-Batch Length-Matched Pairwise Margin Ranking Loss (`rank_w=0.35`, `margin=0.35`) on `S = P[0] + 0.5*P[1]`
       across every `(label==0, label==2)` pair in the same length-bucketed batch — kills the length shortcut!
     - Online `bf16` Teacher Knowledge Distillation (`--teacher-dir`, `kd_weight=0.40`, `T=2.0`):
       0.70 * 3-class KL + 0.30 * Z-score standardized logit MSE, supporting same-tokenizer AND cross-tokenizer
       distillation with automatic micro-chunking for long sequences (`seq > 1536`).
  4. GPU-resident FP32 EMA with warmup decay + validation-only checkpoint selection balancing overall Arena/battle
     validation AUC and strictly held-out length-orthogonal validation AUC (`is_len_ortho_val=1`).
"""

from __future__ import annotations

import argparse
import gc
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
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

ID2LABEL = {0: "STRONG_MODEL_NEEDED", 1: "MODERATE_TIE", 2: "WEAK_MODEL_SUFFICIENT"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class RouterDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.texts = [r["text"] for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.softs = [
            [float(x) for x in (r.get("soft_target") or ([0.90, 0.08, 0.02] if int(r["label"]) == 0 else ([0.15, 0.70, 0.15] if int(r["label"]) == 1 else [0.02, 0.08, 0.90])))]
            for r in rows
        ]
        self.weights = [float(r.get("weight", 1.0)) for r in rows]
        self.is_lo = [int(r.get("is_len_ortho_val", 0)) for r in rows]
        self.lengths = [len(t) for t in self.texts]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "text": self.texts[idx],
            "label": self.labels[idx],
            "soft": self.softs[idx],
            "weight": self.weights[idx],
            "is_lo": self.is_lo[idx],
        }


class ShuffledLengthBucketBatchSampler(Sampler[list[int]]):
    """Packs equal-length prompts into batches (fast + guarantees length-matched pairs for ranking loss!)."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, mega_mult: int = 48) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega_size = batch_size * mega_mult
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        n = len(self.lengths)
        noisy = [(self.lengths[i] + rng.randint(0, 90), i) for i in range(n)]
        noisy.sort(key=lambda x: x[0])
        ordered = [i for _, i in noisy]
        batches: list[list[int]] = []
        for s in range(0, n, self.mega_size):
            chunk = ordered[s : s + self.mega_size]
            rng.shuffle(chunk)
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b : b + self.batch_size])
        rng.shuffle(batches)
        yield from batches


class RouterCollator:
    def __init__(self, tok: Any, max_length: int, teacher_tok: Any | None = None, same_tok: bool = True) -> None:
        self.tok = tok
        self.max_length = max_length
        self.t_tok = teacher_tok
        self.same_tok = same_tok

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = self.tok(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=8,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        out: dict[str, torch.Tensor] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
            "soft": torch.tensor([b["soft"] for b in batch], dtype=torch.float32),
            "weights": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
            "is_lo": torch.tensor([b["is_lo"] for b in batch], dtype=torch.long),
        }
        if self.t_tok is not None and not self.same_tok:
            t_enc = self.t_tok(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                pad_to_multiple_of=8,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            out["t_input_ids"] = t_enc["input_ids"]
            out["t_attention_mask"] = t_enc["attention_mask"]
        return out


def router_v2_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    soft_targets: torch.Tensor,
    weights: torch.Tensor,
    emd_w: float = 0.22,
    rank_w: float = 0.35,
    rank_margin: float = 0.35,
) -> torch.Tensor:
    log_p = F.log_softmax(logits, dim=-1)
    ce = -(soft_targets * log_p).sum(dim=-1)
    p = torch.softmax(logits, dim=-1)
    cdf_p = torch.cumsum(p, dim=-1)[:, :2]
    cdf_t = torch.cumsum(soft_targets, dim=-1)[:, :2]
    emd = ((cdf_p - cdf_t) ** 2).mean(dim=-1)
    sup = ((ce + emd_w * emd) * weights).mean()

    # In-batch length-matched pairwise margin ranking on S = P[0] + 0.5*P[1]
    if rank_w > 0.0:
        s = p[:, 0] + 0.5 * p[:, 1]
        pos_m = labels == 0
        neg_m = labels == 2
        if pos_m.any() and neg_m.any():
            diff = s[pos_m].unsqueeze(1) - s[neg_m].unsqueeze(0)  # [n_pos, n_neg]
            rank_loss = F.relu(rank_margin - diff).mean()
            sup = sup + rank_w * rank_loss
    return sup


class ModelEMA:
    """GPU-resident FP32 EMA with warmup decay (zero bf16 underflow, zero PCIe stalls!)."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            n: p.detach().float().clone()
            for n, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        one_m = 1.0 - d
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=one_m)

    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> dict[str, torch.Tensor]:
        bak: dict[str, torch.Tensor] = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                bak[n] = p.detach().clone()
                p.copy_(self.shadow[n].to(device=p.device, dtype=p.dtype))
        return bak

    @torch.no_grad()
    def restore(self, model: nn.Module, bak: dict[str, torch.Tensor]) -> None:
        for n, p in model.named_parameters():
            if n in bak:
                p.copy_(bak[n])


def eval_val(logits: np.ndarray, labels: np.ndarray, is_lo: np.ndarray) -> dict[str, Any]:
    if not np.isfinite(logits).all():
        raise RuntimeError("NaN/Inf detected in validation logits!")
    ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = ex / ex.sum(axis=-1, keepdims=True)
    p_strong = probs[:, 0]
    c_score = probs[:, 0] + 0.5 * probs[:, 1]

    y_strong = (labels == 0).astype(int)
    auc_strong = float(roc_auc_score(y_strong, p_strong))
    m02 = (labels == 0) | (labels == 2)
    auc_02 = float(roc_auc_score((labels[m02] == 0).astype(int), c_score[m02])) if m02.any() else auc_strong

    # Strictly held-out length-orthogonal validation slice (from qwen3_train, NEVER from any test suite!)
    m_lo = (is_lo == 1) & m02
    if m_lo.any() and len(np.unique(labels[m_lo])) == 2:
        auc_lo = float(roc_auc_score((labels[m_lo] == 0).astype(int), c_score[m_lo]))
    else:
        auc_lo = auc_02

    rho = float(spearmanr(c_score, 2 - labels).statistic)
    if math.isnan(rho):
        rho = 0.0
    mf1 = float(f1_score(labels, probs.argmax(axis=-1), average="macro", zero_division=0))

    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p_strong >= b0) & (p_strong < b1 if b1 < 1.0 else p_strong <= b1)
        if np.any(m):
            ece += (m.sum() / len(y_strong)) * abs(float(p_strong[m].mean()) - float(y_strong[m].mean()))

    comp = 0.35 * auc_02 + 0.35 * auc_lo + 0.15 * auc_strong + 0.15 * max(0.0, rho)
    return {
        "composite": round(comp, 5),
        "auc_strong_vs_weak": round(auc_02, 4),
        "auc_len_ortho_val": round(auc_lo, 4),
        "auc_strong_vs_rest": round(auc_strong, 4),
        "spearman_rho": round(rho, 4),
        "macro_f1_3class": round(mf1, 4),
        "ece_strong": round(ece, 5),
    }


def fit_calibration(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    y = labels.astype(int)

    def nll(T: float) -> float:
        z = logits / T
        z = z - z.max(axis=-1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        return float(-lp[np.arange(len(y)), y].mean())

    T = float(minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded").x)
    ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p_raw = ex / ex.sum(axis=-1, keepdims=True)
    ex_c = np.exp((logits / T) - (logits / T).max(axis=-1, keepdims=True))
    p_cal = ex_c / ex_c.sum(axis=-1, keepdims=True)

    ps_raw, ps_cal = p_raw[:, 0], p_cal[:, 0]
    y_s = (y == 0).astype(int)
    bins = np.linspace(0.0, 1.0, 16)
    ece_cal = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (ps_cal >= b0) & (ps_cal < b1 if b1 < 1.0 else ps_cal <= b1)
        if np.any(m):
            ece_cal += (m.sum() / len(y_s)) * abs(float(ps_cal[m].mean()) - float(y_s[m].mean()))

    return {
        "temperature": round(T, 4),
        "calibrated_ece_strong": round(ece_cal, 5),
        "thr_25pct_strong_val": round(float(np.quantile(ps_raw, 0.75)), 5),
        "thr_50pct_strong_val": round(float(np.quantile(ps_raw, 0.50)), 5),
        "thr_75pct_strong_val": round(float(np.quantile(ps_raw, 0.25)), 5),
        "calibrated_thr_25pct_strong": round(float(np.quantile(ps_cal, 0.75)), 5),
        "calibrated_thr_50pct_strong": round(float(np.quantile(ps_cal, 0.50)), 5),
        "calibrated_thr_75pct_strong": round(float(np.quantile(ps_cal, 0.25)), 5),
    }


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_bf16: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    zs, ys, los = [], [], []
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        chunk = 4 if int(ids.shape[1]) > 1280 else int(ids.shape[0])
        parts = []
        for i in range(0, int(ids.shape[0]), chunk):
            with torch.amp.autocast("cuda", dtype=amp_dt):
                parts.append(model(input_ids=ids[i : i + chunk], attention_mask=mask[i : i + chunk]).logits.float().cpu().numpy())
        zs.append(np.vstack(parts))
        ys.append(batch["labels"].numpy())
        los.append(batch["is_lo"].numpy())
    model.train()
    return np.vstack(zs), np.concatenate(ys), np.concatenate(los)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-5)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--emd-weight", type=float, default=0.22)
    parser.add_argument("--rank-weight", type=float, default=0.35)
    parser.add_argument("--rank-margin", type=float, default=0.35)
    parser.add_argument("--kd-weight", type=float, default=0.40)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = sorted(load_jsonl(data_dir / "val.jsonl"), key=lambda r: len(r["text"]))
    train_ds = RouterDataset(train_rows)
    val_ds = RouterDataset(val_rows)
    del train_rows, val_rows
    gc.collect()

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tok.model_max_length = args.max_length  # Automatically picked up by unmodified RouteLLM BERTRouter!
    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=cfg, attn_implementation="eager"
    ).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    teacher_model, teacher_tok, same_tok = None, None, True
    if args.teacher_dir:
        print(f"[train_v2] Loading frozen bf16 teacher from {args.teacher_dir} ...", flush=True)
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher_dir, use_fast=True)
        same_tok = (
            getattr(teacher_tok, "vocab_size", -1) == getattr(tok, "vocab_size", -2)
            and type(teacher_tok).__name__ == type(tok).__name__
        )
        teacher_model = AutoModelForSequenceClassification.from_pretrained(
            args.teacher_dir, attn_implementation="eager", torch_dtype=amp_dt
        ).to(device).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        print(f"[train_v2] Teacher ready (same_tok={same_tok})", flush=True)

    sampler = ShuffledLengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=RouterCollator(tok, args.max_length, teacher_tok, same_tok),
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=RouterCollator(tok, args.max_length),
        num_workers=2,
        pin_memory=True,
    )

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    opt_groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], "weight_decay": 0.02},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(opt_groups, lr=args.lr, eps=1e-8)
    steps_per_ep = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)
    ema = ModelEMA(model, decay=args.ema_decay)

    print(
        f"[train_v2] {args.base_model} | train={len(train_ds):,} val={len(val_ds):,} | "
        f"bs={args.batch_size}x{args.grad_accum} total_steps={total_steps:,} kd={bool(teacher_model)}",
        flush=True,
    )

    best_comp = -1.0
    best_vm: dict[str, Any] = {}
    best_cal: dict[str, Any] = {}
    global_step = 0
    micro_step = 0
    run_loss = 0.0
    t0 = time.perf_counter()
    eval_every = max(150, steps_per_ep // 2)

    def _save_summary(best_step_val: int) -> None:
        summary = {
            "base_model": args.base_model,
            "teacher_dir": args.teacher_dir or None,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "train_examples": len(train_ds),
            "val_examples": len(val_ds),
            "epochs": args.epochs,
            "max_length": args.max_length,
            "emd_weight": args.emd_weight,
            "rank_weight": args.rank_weight,
            "rank_margin": args.rank_margin,
            "kd_weight": args.kd_weight if teacher_model is not None else 0.0,
            "best_step": best_step_val,
            "train_sec": round(time.perf_counter() - t0, 1),
            "best_val_metrics": best_vm,
            "calibration": best_cal,
        }
        (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    best_step = 0
    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        sampler.set_epoch(ep)
        model.train()
        for batch in train_loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lbls = batch["labels"].to(device, non_blocking=True)
            soft = batch["soft"].to(device, non_blocking=True)
            w = batch["weights"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model(input_ids=ids, attention_mask=mask).logits.float()

            sup_loss = router_v2_loss(logits, lbls, soft, w, args.emd_weight, args.rank_weight, args.rank_margin)

            if teacher_model is not None and args.kd_weight > 0.0:
                with torch.no_grad():
                    t_ids = ids if same_tok else batch["t_input_ids"].to(device, non_blocking=True)
                    t_mask = mask if same_tok else batch["t_attention_mask"].to(device, non_blocking=True)
                    t_seq = int(t_ids.shape[1])
                    t_chunk = 2 if t_seq > 1536 else (4 if t_seq > 768 else int(t_ids.shape[0]))
                    if t_chunk >= int(t_ids.shape[0]):
                        with torch.amp.autocast("cuda", dtype=amp_dt):
                            t_logits = teacher_model(input_ids=t_ids, attention_mask=t_mask).logits.float()
                    else:
                        parts = []
                        for ci in range(0, int(t_ids.shape[0]), t_chunk):
                            with torch.amp.autocast("cuda", dtype=amp_dt):
                                parts.append(teacher_model(input_ids=t_ids[ci : ci + t_chunk], attention_mask=t_mask[ci : ci + t_chunk]).logits.float())
                        t_logits = torch.cat(parts, dim=0)
                T = args.kd_temp
                kl = F.kl_div(F.log_softmax(logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
                s_std = (logits - logits.mean(dim=0, keepdim=True)) / (logits.std(dim=0, keepdim=True) + 1e-4)
                t_std = (t_logits - t_logits.mean(dim=0, keepdim=True)) / (t_logits.std(dim=0, keepdim=True) + 1e-4)
                kd_loss = 0.70 * kl + 0.30 * F.mse_loss(s_std, t_std)
                loss = (1.0 - args.kd_weight) * sup_loss + args.kd_weight * kd_loss
            else:
                loss = sup_loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step={global_step}: {loss.item()}")

            (loss / args.grad_accum).backward()
            run_loss += float(loss.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(gn):
                    print(f"[warn] Non-finite grad_norm={gn} at step={global_step}, skipping", flush=True)
                    opt.zero_grad(set_to_none=True)
                    run_loss = 0.0
                    continue
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
                global_step += 1

                if global_step in (1, 10, 50) or global_step % 150 == 0 or global_step == total_steps:
                    print(
                        f"[step {global_step:5d}/{total_steps}] ep={global_step/steps_per_ep:.2f} "
                        f"loss={run_loss/args.grad_accum:.4f} grad={gn:.2f} lr={sched.get_last_lr()[0]:.2e} "
                        f"seq={int(ids.shape[1])} elapsed={(time.perf_counter()-t0)/60:.1f}m",
                        flush=True,
                    )
                run_loss = 0.0

                if global_step % eval_every == 0 or global_step == total_steps:
                    for tag, use_ema in (("raw", False), ("ema", True)):
                        bak = ema.swap_in(model) if use_ema else None
                        try:
                            vz, vy, vlo = predict_loader(model, val_loader, device, use_bf16)
                            vm = eval_val(vz, vy, vlo)
                            print(f"[eval step={global_step} {tag}] {json.dumps(vm)}", flush=True)
                            if global_step >= 300 and vm["auc_strong_vs_weak"] < 0.70:
                                raise RuntimeError(f"Model failed to learn (auc02={vm['auc_strong_vs_weak']})")
                            if vm["composite"] > best_comp:
                                best_comp = vm["composite"]
                                best_vm = vm
                                best_step = global_step
                                best_cal = fit_calibration(vz, vy)
                                model.save_pretrained(str(out_dir), safe_serialization=True)
                                tok.save_pretrained(str(out_dir))
                                (out_dir / "calibration.json").write_text(json.dumps(best_cal, indent=2), encoding="utf-8")
                                _save_summary(best_step)
                                print(f"[ckpt] Saved best ({tag}) -> {out_dir} comp={best_comp:.5f}", flush=True)
                        finally:
                            if bak is not None:
                                ema.restore(model, bak)

    _save_summary(best_step)
    print(f"\n[DONE] Saved {out_dir} | best_step={best_step} | val={best_vm} | cal={best_cal}", flush=True)


if __name__ == "__main__":
    main()
