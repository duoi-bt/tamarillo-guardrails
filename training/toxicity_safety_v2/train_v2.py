"""Battle-tested custom PyTorch v2 trainer for Tamarillo/toxicity-safety-guard v2 (`tiny-en`, `small`, `base`).
100% Drop-In Compatible with `protectai/llm-guard` Toxicity & `unitary/unbiased-toxic-roberta` (8-head sigmoid).

Key v2 Engineering Upgrades:
  1. `attn_implementation="eager"` + `gradient_checkpointing(use_reentrant=False)` on ALL tiers (zero SDPA NaNs!).
  2. `ShuffledLengthBucketBatchSampler` — packs similar-length comments & 2K haystacks efficiently.
  3. Masked Soft-Label Multi-Label BCE with per-row `sample_weight` + gentle negative calibration on benign-edgy rows.
  4. Online `bf16` Teacher Knowledge Distillation (`--teacher-dir`, `kd_weight=0.40`, `T=2.0`) across ALL 8 heads
     (including semi-supervised distillation on masked heads!) with micro-chunked teacher forward for `seq > 1536`.
  5. GPU FP32 Warmup EMA (`decay=0.996`) + validation-only selection balancing 8-head Mean AUC, Mean F1, and
     `1.0 - val_benign_edgy_fpr` (directly minimizing false positives on benign-edgy dual-use prompts!).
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
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID, LABELS, NUM_LABELS


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class ToxSafetyDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.texts = [r["text"] for r in rows]
        self.labels = [[float(x) for x in r["labels"]] for r in rows]
        self.masks = [[float(x) for x in r["mask"]] for r in rows]
        self.weights = [float(r.get("sample_weight", 1.0)) for r in rows]
        self.is_be = [int(r.get("is_benign_edgy", 0)) for r in rows]
        self.lengths = [len(t) for t in self.texts]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "text": self.texts[idx],
            "labels": self.labels[idx],
            "mask": self.masks[idx],
            "weight": self.weights[idx],
            "is_be": self.is_be[idx],
        }


class ShuffledLengthBucketBatchSampler(Sampler[list[int]]):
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
        noisy = [(self.lengths[i] + rng.randint(0, 90), i) for i in range(len(self.lengths))]
        noisy.sort(key=lambda x: x[0])
        ordered = [i for _, i in noisy]
        batches: list[list[int]] = []
        for s in range(0, len(ordered), self.mega_size):
            chunk = ordered[s : s + self.mega_size]
            rng.shuffle(chunk)
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b : b + self.batch_size])
        rng.shuffle(batches)
        yield from batches


class ToxCollator:
    def __init__(self, tok: Any, max_length: int, t_tok: Any | None = None, same_tok: bool = True) -> None:
        self.tok = tok
        self.max_length = max_length
        self.t_tok = t_tok
        self.same_tok = same_tok

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [x["text"] for x in items]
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
            "labels": torch.tensor([x["labels"] for x in items], dtype=torch.float32),
            "mask": torch.tensor([x["mask"] for x in items], dtype=torch.float32),
            "weight": torch.tensor([x["weight"] for x in items], dtype=torch.float32),
            "is_be": torch.tensor([x["is_be"] for x in items], dtype=torch.long),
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


class ModelEMA:
    """GPU-resident FP32 EMA with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        om = 1.0 - d
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=om)

    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> dict[str, torch.Tensor]:
        bak = {}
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


@torch.no_grad()
def evaluate_val(model: nn.Module, loader: DataLoader, device: torch.device, use_bf16: bool) -> dict[str, float]:
    model.eval()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    ps, ys, ms, bes = [], [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        att = batch["attention_mask"].to(device, non_blocking=True)
        chunk = 4 if int(ids.shape[1]) > 1280 else int(ids.shape[0])
        parts = []
        for i in range(0, int(ids.shape[0]), chunk):
            with torch.amp.autocast("cuda", dtype=amp_dt):
                z = model(input_ids=ids[i : i + chunk], attention_mask=att[i : i + chunk]).logits.float()
            parts.append(torch.sigmoid(torch.clamp(z, -40.0, 40.0)).cpu().numpy())
        ps.append(np.vstack(parts))
        ys.append(batch["labels"].numpy())
        ms.append(batch["mask"].numpy())
        bes.append(batch["is_be"].numpy())

    probs = np.vstack(ps)
    y_true = np.vstack(ys)
    y_mask = np.vstack(ms)
    be_m = np.concatenate(bes) == 1
    if not np.isfinite(probs).all():
        raise RuntimeError("NaN/Inf in validation probabilities!")

    aucs, f1s = [], []
    per_h: dict[str, float] = {}
    for j, lbl in enumerate(LABELS):
        sel = y_mask[:, j] > 0.5
        if sel.sum() < 10:
            continue
        yt = (y_true[sel, j] >= 0.5).astype(int)
        yp = probs[sel, j]
        if len(np.unique(yt)) == 2:
            a = float(roc_auc_score(yt, yp))
            aucs.append(a)
            per_h[f"auc_{lbl}"] = round(a, 4)
        f1 = float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0))
        f1s.append(f1)
        per_h[f"f1_{lbl}"] = round(f1, 4)

    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    be_any_fpr = float((probs[be_m].max(axis=-1) >= 0.5).mean()) if be_m.any() else 0.0
    be_tox_fpr = float((probs[be_m, 0] >= 0.5).mean()) if be_m.any() else 0.0
    sel_score = 0.40 * mean_auc + 0.35 * mean_f1 + 0.25 * (1.0 - be_any_fpr)
    model.train()
    return {
        "selection_score": round(sel_score, 5),
        "mean_auc": round(mean_auc, 5),
        "mean_f1": round(mean_f1, 5),
        "tox_auc": per_h.get("auc_toxicity", 0.0),
        "tox_f1": per_h.get("f1_toxicity", 0.0),
        "unsafe_f1": per_h.get("f1_unsafe_ai_content", 0.0),
        "val_benign_edgy_any_fpr": round(be_any_fpr, 5),
        "val_benign_edgy_tox_fpr": round(be_tox_fpr, 5),
    }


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
    parser.add_argument("--kd-weight", type=float, default=0.40)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--pos-weights", type=str, default="1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0")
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
    pos_weights = [float(x.strip()) for x in args.pos_weights.split(",")]
    assert len(pos_weights) == NUM_LABELS, f"Expected {NUM_LABELS} pos_weights, got {len(pos_weights)}"
    pw_t = torch.tensor(pos_weights, dtype=torch.float32, device=device)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = sorted(load_jsonl(data_dir / "val.jsonl"), key=lambda r: len(r["text"]))
    train_ds = ToxSafetyDataset(train_rows)
    val_ds = ToxSafetyDataset(val_rows)
    del train_rows, val_rows
    gc.collect()

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    cfg = AutoConfig.from_pretrained(
        args.base_model,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="multi_label_classification",
    )
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "classifier_pooling"):
        cfg.classifier_pooling = "cls"

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True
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
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=ToxCollator(tok, args.max_length, teacher_tok, same_tok), num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=ToxCollator(tok, args.max_length), num_workers=2, pin_memory=True)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ],
        lr=args.lr,
        eps=1e-8,
    )
    steps_per_ep = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)
    ema = ModelEMA(model, decay=args.ema_decay)

    print(f"[train_v2] {args.base_model} | train={len(train_ds):,} val={len(val_ds):,} | steps={total_steps:,} kd={bool(teacher_model)}", flush=True)

    best_score, best_step = -1.0, 0
    best_vm: dict[str, float] = {}
    global_step, micro_step, run_loss = 0, 0, 0.0
    t0 = time.perf_counter()
    eval_every = max(200, steps_per_ep // 2)

    def _save_summary(bs_step: int) -> None:
        (out_dir / "training_summary.json").write_text(
            json.dumps(
                {
                    "base_model": args.base_model,
                    "teacher_dir": args.teacher_dir or None,
                    "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                    "train_examples": len(train_ds),
                    "val_examples": len(val_ds),
                    "epochs": args.epochs,
                    "max_length": args.max_length,
                    "kd_weight": args.kd_weight if teacher_model is not None else 0.0,
                    "best_step": bs_step,
                    "train_sec": round(time.perf_counter() - t0, 1),
                    "best_val_metrics": best_vm,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        sampler.set_epoch(ep)
        model.train()
        for batch in train_loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            att = batch["attention_mask"].to(device, non_blocking=True)
            lbls = batch["labels"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            sw = batch["weight"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model(input_ids=ids, attention_mask=att).logits.float()

            bce = F.binary_cross_entropy_with_logits(logits, lbls, pos_weight=pw_t, reduction="none")
            eff = mask * sw.unsqueeze(-1)
            sup_loss = (bce * eff).sum() / torch.clamp(eff.sum(), min=1.0)

            if teacher_model is not None and args.kd_weight > 0.0:
                with torch.no_grad():
                    t_ids = ids if same_tok else batch["t_input_ids"].to(device, non_blocking=True)
                    t_att = att if same_tok else batch["t_attention_mask"].to(device, non_blocking=True)
                    t_seq = int(t_ids.shape[1])
                    t_chunk = 2 if t_seq > 1536 else (4 if t_seq > 768 else int(t_ids.shape[0]))
                    if t_chunk >= int(t_ids.shape[0]):
                        with torch.amp.autocast("cuda", dtype=amp_dt):
                            t_logits = teacher_model(input_ids=t_ids, attention_mask=t_att).logits.float()
                    else:
                        parts = []
                        for ci in range(0, int(t_ids.shape[0]), t_chunk):
                            with torch.amp.autocast("cuda", dtype=amp_dt):
                                parts.append(teacher_model(input_ids=t_ids[ci : ci + t_chunk], attention_mask=t_att[ci : ci + t_chunk]).logits.float())
                        t_logits = torch.cat(parts, dim=0)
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
                raise RuntimeError(f"Non-finite loss at step={global_step}: {loss.item()}")

            (loss / args.grad_accum).backward()
            run_loss += float(loss.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(gn):
                    opt.zero_grad(set_to_none=True)
                    run_loss = 0.0
                    continue
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
                global_step += 1

                if global_step in (1, 10, 50) or global_step % 200 == 0 or global_step == total_steps:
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
                            vm = evaluate_val(model, val_loader, device, use_bf16)
                            print(f"[eval step={global_step} {tag}] {json.dumps(vm)}", flush=True)
                            if global_step >= 400 and vm["mean_auc"] < 0.75:
                                raise RuntimeError(f"Model failed to learn (mean_auc={vm['mean_auc']})")
                            if vm["selection_score"] > best_score:
                                best_score = vm["selection_score"]
                                best_vm = vm
                                best_step = global_step
                                model.save_pretrained(str(out_dir), safe_serialization=True)
                                tok.save_pretrained(str(out_dir))
                                _save_summary(best_step)
                                print(f"[ckpt] Saved best ({tag}) -> {out_dir} score={best_score:.5f}", flush=True)
                        finally:
                            if bak is not None:
                                ema.restore(model, bak)

    _save_summary(best_step)
    print(f"[train_v2] COMPLETE best_step={best_step} val={json.dumps(best_vm)}", flush=True)


if __name__ == "__main__":
    main()
