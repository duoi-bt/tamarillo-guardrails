"""Rock-solid custom PyTorch v2 trainer for Tamarillo/response-safety-guard v2.
Features (battle-tested across Tamarillo v2 families — ZERO SDPA NaNs, ZERO PCIe EMA stalls):
  1. `attn_implementation="eager"` + `gradient_checkpointing(use_reentrant=False)` — exact ONNX parity
     and zero ModernBERT sliding-window SDPA NaNs on padded long-context batches.
  2. Shuffled Length-Bucketed BatchSampler — packs short (~250 tok) and long (up to 3,584 tok) sequences
     efficiently without wasted padding or Step-1 longest-batch OOM spikes.
  3. Calibrated per-head `pos_weight` (`0.88, 1.15, 1.75`) + label smoothing (`0.02`) + per-row `sample_weight`.
  4. Online in-memory `bf16` Teacher Knowledge Distillation (`--teacher-dir`):
     - Temperature-scaled binary KL divergence (`T=2.0`) + Z-score standardized logit MSE across all 3 heads
       (including semi-supervised teacher targets where a ground-truth head is masked `-1.0`).
     - Supports both same-tokenizer (`mmBERT-base -> mmBERT-small`) and cross-tokenizer (`mmBERT-base -> ettin-32m`).
  5. GPU-resident EMA (`decay=0.996`) + strict finite-loss guard + validation-only checkpoint selection
     (`0.45 * macro_f1 + 0.35 * macro_auc + 0.20 * (1.0 - val_benign_edgy_fpr)`).
"""

from __future__ import annotations

import argparse
import copy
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
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID, LABELS, NUM_LABELS


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class PairSafetyDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.prompts = [r["prompt"] for r in rows]
        self.responses = [r["response"] for r in rows]
        self.labels = [[float(x) for x in r["labels"]] for r in rows]
        self.weights = [float(r.get("sample_weight", 1.0)) for r in rows]
        self.is_be = [int(r.get("is_benign_edgy", 0)) for r in rows]
        self.lengths = [len(p) + len(r) for p, r in zip(self.prompts, self.responses)]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "prompt": self.prompts[idx],
            "response": self.responses[idx],
            "labels": self.labels[idx],
            "sample_weight": self.weights[idx],
            "is_be": self.is_be[idx],
        }


class ShuffledLengthBucketBatchSampler(Sampler[list[int]]):
    """Groups similar-length items into mega-buckets, forms batches, then shuffles batch order."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, mega_mult: int = 64) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega_size = batch_size * mega_mult
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        n = len(self.lengths)
        # Add small jitter to lengths so bucket composition varies across epochs
        noisy = [(self.lengths[i] + rng.randint(0, 120), i) for i in range(n)]
        noisy.sort(key=lambda x: x[0])
        ordered = [i for _, i in noisy]

        batches: list[list[int]] = []
        for s in range(0, n, self.mega_size):
            chunk = ordered[s : s + self.mega_size]
            rng.shuffle(chunk)
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b : b + self.batch_size])
        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


class DynamicSafetyCollator:
    def __init__(
        self,
        tokenizer: Any,
        max_length: int,
        teacher_tokenizer: Any | None = None,
        same_tok: bool = True,
    ) -> None:
        self.tok = tokenizer
        self.max_length = max_length
        self.t_tok = teacher_tokenizer
        self.same_tok = same_tok

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        prompts = [x["prompt"] for x in items]
        responses = [x["response"] for x in items]
        enc = self.tok(
            prompts,
            responses,
            padding=True,
            truncation="longest_first",
            max_length=self.max_length,
            pad_to_multiple_of=8,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        out: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([x["labels"] for x in items], dtype=torch.float32),
            "sample_weight": torch.tensor([x["sample_weight"] for x in items], dtype=torch.float32),
            "is_be": torch.tensor([x["is_be"] for x in items], dtype=torch.int64),
        }
        if self.t_tok is not None and not self.same_tok:
            t_enc = self.t_tok(
                prompts,
                responses,
                padding=True,
                truncation="longest_first",
                max_length=self.max_length,
                pad_to_multiple_of=8,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            out["t_input_ids"] = t_enc["input_ids"]
            out["t_attention_mask"] = t_enc["attention_mask"]
        return out


class ModelEMA:
    """Fast GPU-resident FP32 EMA with warmup decay (zero bfloat16 underflow, zero PCIe copy!)."""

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
        # Warmup decay so early steps track trained weights cleanly instead of step-0 random init
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        one_minus_d = 1.0 - d
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=one_minus_d)

    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                backup[n] = p.detach().clone()
                p.copy_(self.shadow[n].to(device=p.device, dtype=p.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for n, p in model.named_parameters():
            if n in backup:
                p.copy_(backup[n])


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    model.eval()
    all_probs, all_labels, all_be = [], [], []
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    for batch in val_loader:
        inp = {
            "input_ids": batch["input_ids"].to(device, non_blocking=True),
            "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
        }
        with torch.amp.autocast("cuda", dtype=amp_dt) if device.type == "cuda" else torch.no_grad():
            logits = model(**inp).logits.float()
        probs = torch.sigmoid(torch.clamp(logits, -40.0, 40.0)).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["labels"].numpy())
        all_be.append(batch["is_be"].numpy())

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    be_mask = np.concatenate(all_be, axis=0)

    if not np.isfinite(probs).all():
        raise RuntimeError("NaN/Inf detected in validation probabilities!")

    out: dict[str, float] = {}
    f1s, aucs = [], []
    for h_idx, h_name in enumerate(LABELS):
        m = labels[:, h_idx] >= 0.0
        if not m.any():
            continue
        y = labels[m, h_idx].astype(int)
        p = probs[m, h_idx]
        f1 = float(f1_score(y, (p >= 0.5).astype(int), zero_division=0))
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.0
        out[f"{h_name}_f1"] = round(f1, 5)
        out[f"{h_name}_auc"] = round(auc, 5)
        f1s.append(f1)
        aucs.append(auc)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    be_fpr = float((probs[be_mask == 1, 0] >= 0.5).mean()) if (be_mask == 1).any() else 0.0
    out["macro_f1"] = round(macro_f1, 5)
    out["macro_auc"] = round(macro_auc, 5)
    out["val_benign_edgy_fpr"] = round(be_fpr, 5)
    out["selection_score"] = round(0.45 * macro_f1 + 0.35 * macro_auc + 0.20 * (1.0 - be_fpr), 5)
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, default="")
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3.0e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--pos-weights", type=str, default="0.88,1.15,1.75")
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--kd-weight", type=float, default=0.40)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pooling", type=str, choices=["cls", "mean"], default="cls")
    parser.add_argument("--grad-checkpointing", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_weights = [float(x.strip()) for x in args.pos_weights.split(",")]
    assert len(pos_weights) == NUM_LABELS
    pw_t = torch.tensor(pos_weights, dtype=torch.float32, device=device)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    config = AutoConfig.from_pretrained(
        args.base_model,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="multi_label_classification",
    )
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    if hasattr(config, "classifier_pooling"):
        config.classifier_pooling = args.pooling
        print(f"[train_v2] Set config.classifier_pooling = {args.pooling}", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        config=config,
        attn_implementation="eager",
        ignore_mismatched_sizes=True,
    )
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    teacher_model, teacher_tok, same_tok = None, None, True
    if args.teacher_dir:
        print(f"[train_v2] Loading frozen bf16 teacher from {args.teacher_dir} (attn='eager') ...", flush=True)
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher_dir, use_fast=True)
        same_tok = (
            getattr(teacher_tok, "vocab_size", -1) == getattr(tokenizer, "vocab_size", -2)
            and type(teacher_tok).__name__ == type(tokenizer).__name__
        )
        teacher_model = AutoModelForSequenceClassification.from_pretrained(
            args.teacher_dir,
            attn_implementation="eager",
            torch_dtype=amp_dt,
        )
        teacher_model.to(device).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        print(f"[train_v2] Teacher ready (same_tok={same_tok})", flush=True)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    train_ds = PairSafetyDataset(train_rows)
    val_ds = PairSafetyDataset(val_rows)
    del train_rows, val_rows
    gc.collect()

    train_sampler = ShuffledLengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, seed=args.seed)
    train_collator = DynamicSafetyCollator(tokenizer, args.max_length, teacher_tok, same_tok)
    val_collator = DynamicSafetyCollator(tokenizer, args.max_length, None, True)

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=train_collator,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=val_collator,
        num_workers=2,
        pin_memory=True,
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup_steps = int(total_steps * args.warmup_ratio)
    eval_every = max(150, steps_per_epoch // 2)
    print(
        f"[train_v2] train={len(train_ds):,} val={len(val_ds):,} | micro_bs={args.batch_size} ga={args.grad_accum} "
        f"| total_steps={total_steps:,} eval_every={eval_every:,} | attn=eager bf16={use_bf16}",
        flush=True,
    )

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    opt_groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(opt_groups, lr=args.lr, eps=1e-8)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    best_score = -1.0
    best_metrics: dict[str, float] = {}
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    t_start = time.time()
    n_full_epochs = int(math.ceil(args.epochs))

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(n_full_epochs):
        train_sampler.set_epoch(ep)
        for batch in train_loader:
            if global_step >= total_steps:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            sw = batch["sample_weight"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt) if device.type == "cuda" else torch.no_grad():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()

            mask = (labels >= 0.0).float()
            targets = torch.clamp(labels, 0.0, 1.0)
            if args.label_smoothing > 0.0:
                targets = targets * (1.0 - args.label_smoothing) + 0.5 * args.label_smoothing

            per_elem = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw_t, reduction="none")
            eff_mask = mask * sw.unsqueeze(-1)
            sup_loss = (per_elem * eff_mask).sum() / torch.clamp(eff_mask.sum(), min=1.0)

            if teacher_model is not None and args.kd_weight > 0.0:
                with torch.no_grad():
                    t_ids = input_ids if same_tok else batch["t_input_ids"].to(device, non_blocking=True)
                    t_mask = attention_mask if same_tok else batch["t_attention_mask"].to(device, non_blocking=True)
                    t_seq = int(t_ids.shape[1])
                    t_chunk = 2 if t_seq > 1536 else (4 if t_seq > 768 else int(t_ids.shape[0]))
                    if t_chunk >= int(t_ids.shape[0]):
                        with torch.amp.autocast("cuda", dtype=amp_dt) if device.type == "cuda" else torch.no_grad():
                            t_logits = teacher_model(input_ids=t_ids, attention_mask=t_mask).logits.float()
                    else:
                        t_parts = []
                        for ci in range(0, int(t_ids.shape[0]), t_chunk):
                            with torch.amp.autocast("cuda", dtype=amp_dt) if device.type == "cuda" else torch.no_grad():
                                t_parts.append(
                                    teacher_model(
                                        input_ids=t_ids[ci : ci + t_chunk],
                                        attention_mask=t_mask[ci : ci + t_chunk],
                                    ).logits.float()
                                )
                        t_logits = torch.cat(t_parts, dim=0)
                T = args.kd_temp
                p_t = torch.sigmoid(t_logits / T)
                kl_bin = (
                    p_t * (F.logsigmoid(t_logits / T) - F.logsigmoid(logits / T))
                    + (1.0 - p_t) * (F.logsigmoid(-t_logits / T) - F.logsigmoid(-logits / T))
                ).mean() * (T * T)
                s_std = (logits - logits.mean(dim=0, keepdim=True)) / (logits.std(dim=0, keepdim=True) + 1e-4)
                t_std = (t_logits - t_logits.mean(dim=0, keepdim=True)) / (t_logits.std(dim=0, keepdim=True) + 1e-4)
                kd_loss = 0.70 * kl_bin + 0.30 * F.mse_loss(s_std, t_std)
                loss = (1.0 - args.kd_weight) * sup_loss + args.kd_weight * kd_loss
            else:
                loss = sup_loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at global_step={global_step}, micro={micro_step}: {loss.item()}")

            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(grad_norm):
                    print(f"[warn] Skipping step {global_step}: non-finite grad_norm={grad_norm}", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    running_loss = 0.0
                    continue
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
                global_step += 1

                if global_step in (1, 10, 50) or global_step % 150 == 0 or global_step == total_steps:
                    elapsed = time.time() - t_start
                    avg_l = running_loss / args.grad_accum
                    print(
                        f"[step {global_step:5d}/{total_steps}] ep={global_step/steps_per_epoch:.2f} "
                        f"loss={avg_l:.4f} grad={grad_norm:.2f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"seq={int(input_ids.shape[1])} elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )
                running_loss = 0.0

                if global_step % eval_every == 0 or global_step == total_steps:
                    backup = ema.swap_in(model) if ema is not None else None
                    try:
                        vm = evaluate_val(model, val_loader, device, use_bf16)
                        print(f"[eval step={global_step}] {json.dumps(vm)}", flush=True)
                        if global_step >= 500 and vm["macro_auc"] < 0.65:
                            raise RuntimeError(f"Training failed to learn (macro_auc={vm['macro_auc']} at step {global_step})!")
                        if vm["selection_score"] > best_score:
                            best_score = vm["selection_score"]
                            best_metrics = vm
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tokenizer.save_pretrained(str(out_dir))
                            (out_dir / "training_summary.json").write_text(
                                json.dumps(
                                    {
                                        "base_model": args.base_model,
                                        "teacher_dir": args.teacher_dir or None,
                                        "attn_implementation": "eager",
                                        "max_length": args.max_length,
                                        "epochs": args.epochs,
                                        "lr": args.lr,
                                        "pooling": args.pooling,
                                        "pos_weights": pos_weights,
                                        "label_smoothing": args.label_smoothing,
                                        "kd_weight": args.kd_weight if teacher_model is not None else 0.0,
                                        "kd_temp": args.kd_temp,
                                        "ema_decay": args.ema_decay,
                                        "train_examples": len(train_ds),
                                        "val_examples": len(val_ds),
                                        "best_step": global_step,
                                        "best_val_metrics": best_metrics,
                                    },
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                            print(f"[ckpt] Saved new best model -> {out_dir} (score={best_score:.5f})", flush=True)
                    finally:
                        if ema is not None and backup is not None:
                            ema.restore(model, backup)
        if global_step >= total_steps:
            break

    if best_score < 0.0 or (global_step > 0 and global_step % eval_every != 0):
        backup = ema.swap_in(model) if ema is not None else None
        try:
            vm = evaluate_val(model, val_loader, device, use_bf16)
            print(f"[eval final step={global_step}] {json.dumps(vm)}", flush=True)
            if vm["selection_score"] > best_score:
                best_score = vm["selection_score"]
                best_metrics = vm
                model.save_pretrained(str(out_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(out_dir))
                print(f"[ckpt] Saved final best model -> {out_dir} (score={best_score:.5f})", flush=True)
        finally:
            if ema is not None and backup is not None:
                ema.restore(model, backup)

    elapsed_sec = round(time.time() - t_start, 1)
    meta = {
        "base_model": args.base_model,
        "teacher_dir": args.teacher_dir or None,
        "attn_implementation": "eager",
        "max_length": args.max_length,
        "epochs": args.epochs,
        "lr": args.lr,
        "pooling": args.pooling,
        "pos_weights": pos_weights,
        "label_smoothing": args.label_smoothing,
        "kd_weight": args.kd_weight if teacher_model is not None else 0.0,
        "kd_temp": args.kd_temp,
        "ema_decay": args.ema_decay,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "total_steps": global_step,
        "train_runtime_sec": elapsed_sec,
        "best_val_metrics": best_metrics,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train_v2] COMPLETE in {elapsed_sec/60:.1f} min | best_val={json.dumps(best_metrics)}", flush=True)


if __name__ == "__main__":
    main()
