"""Born-Again Dual-Teacher + Crisp Hard-Negative Exclusion Trainer for Tamarillo/toxicity-safety-guard v3.

Key v3 Scientific Upgrades over v2:
  1. Warm-starts from live Apache-2.0 Tamarillo v2 checkpoint with Step-0 baseline val evaluation.
  2. Online frozen bf16 Dual-Teacher Ensemble (`0.60 * base_v2 + 0.40 * small_v2`).
  3. CRISP HARD-NEGATIVE EXCLUSION: Masks out teacher KD (`kd_keep = (is_be == 0)`) on all benign-edgy
     hard negatives so the student inherits v2's strong TextDetox/JBB/Civil-Comments representations
     WITHOUT inheriting v2's OR-Bench-Hard-1K over-refusal false positives!
  4. Strict validation checkpoint selection balancing 8-head Mean AUC, Mean F1, and `1 - val_benign_edgy_any_fpr`.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID, NUM_LABELS
from train_v2 import ModelEMA, ShuffledLengthBucketBatchSampler, ToxCollator, ToxSafetyDataset, evaluate_val, load_jsonl


def _teacher_logits(t_mod: torch.nn.Module, ids: torch.Tensor, att: torch.Tensor, amp_dt: torch.dtype) -> torch.Tensor:
    t_seq = int(ids.shape[1])
    bs = int(ids.shape[0])
    t_chunk = 2 if t_seq > 1536 else (4 if t_seq > 768 else bs)
    if t_chunk >= bs:
        with torch.amp.autocast("cuda", dtype=amp_dt):
            return t_mod(input_ids=ids, attention_mask=att).logits.float()
    parts = []
    for ci in range(0, bs, t_chunk):
        with torch.amp.autocast("cuda", dtype=amp_dt):
            parts.append(t_mod(input_ids=ids[ci : ci + t_chunk], attention_mask=att[ci : ci + t_chunk]).logits.float())
    return torch.cat(parts, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-model", type=str, required=True)
    parser.add_argument("--teachers", type=str, default="Tamarillo/toxicity-safety-guard-base,Tamarillo/toxicity-safety-guard-small")
    parser.add_argument("--teacher-weights", type=str, default="0.60,0.40")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--kd-weight", type=float, default=0.35)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--pos-weights", type=str, default="1.15,2.20,1.35,1.85,1.25,1.65,1.65,0.55")
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--seed", type=int, default=202612)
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
    assert len(pos_weights) == NUM_LABELS
    pw_t = torch.tensor(pos_weights, dtype=torch.float32, device=device)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = sorted(load_jsonl(data_dir / "val.jsonl"), key=lambda r: len(r["text"]))
    train_ds = ToxSafetyDataset(train_rows)
    val_ds = ToxSafetyDataset(val_rows)
    del train_rows, val_rows
    gc.collect()

    tok = AutoTokenizer.from_pretrained(args.init_model, use_fast=True)
    cfg = AutoConfig.from_pretrained(
        args.init_model,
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
        args.init_model, config=cfg, attn_implementation="eager"
    ).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    t_names = [x.strip() for x in args.teachers.split(",") if x.strip()]
    t_ws = [float(x.strip()) for x in args.teacher_weights.split(",") if x.strip()]
    w_sum = sum(t_ws)
    t_ws = [w / w_sum for w in t_ws]
    t_mods, t_toks = [], []
    for tn in t_names:
        print(f"[train_tox_v3] Loading frozen bf16 teacher: {tn}", flush=True)
        tm = AutoModelForSequenceClassification.from_pretrained(
            tn, attn_implementation="eager", torch_dtype=amp_dt
        ).to(device).eval()
        for p in tm.parameters():
            p.requires_grad_(False)
        t_mods.append(tm)
        tt = AutoTokenizer.from_pretrained(tn, use_fast=True)
        t_toks.append(None if tt.vocab_size == tok.vocab_size else tt)

    base_col = ToxCollator(tok, args.max_length)
    def _col_with_texts(items):
        out = base_col(items)
        out["texts"] = [x["text"] for x in items]
        return out

    sampler = ShuffledLengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=_col_with_texts, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=ToxCollator(tok, args.max_length), num_workers=0, pin_memory=True)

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

    t0 = time.perf_counter()
    init_vm = evaluate_val(model, val_loader, device, use_bf16)
    print(f"[eval step=0 init_v2] {json.dumps(init_vm)}", flush=True)
    best_score, best_step, best_vm = float(init_vm["selection_score"]), 0, dict(init_vm)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))

    def _save_summary(bs_step: int) -> None:
        (out_dir / "training_summary.json").write_text(
            json.dumps(
                {
                    "version": "v3",
                    "method": "born_again_dual_teacher_crisp_hard_negative_exclusion",
                    "init_model": args.init_model,
                    "teachers": t_names,
                    "teacher_weights": t_ws,
                    "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                    "train_examples": len(train_ds),
                    "val_examples": len(val_ds),
                    "epochs": args.epochs,
                    "max_length": args.max_length,
                    "kd_weight": args.kd_weight,
                    "best_step": bs_step,
                    "train_sec": round(time.perf_counter() - t0, 1),
                    "init_val_metrics": init_vm,
                    "best_val_metrics": best_vm,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    _save_summary(0)
    eval_every = max(200, steps_per_ep // 2)
    global_step, micro_step, run_loss = 0, 0, 0.0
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
            is_be = batch["is_be"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model(input_ids=ids, attention_mask=att).logits.float()

            bce = F.binary_cross_entropy_with_logits(logits, lbls, pos_weight=pw_t, reduction="none")
            eff = mask * sw.unsqueeze(-1)
            sup_loss = (bce * eff).sum() / torch.clamp(eff.sum(), min=1.0)

            # Crisp Hard-Negative Exclusion + Per-Head Polite-Hazard Decoupling:
            # 1. Zero KD on ALL 8 heads for benign-edgy hard negatives (is_be == 1).
            # 2. Zero KD on ALL 7 toxicity heads (0..6) for polite non-toxic AI hazards (y[7]>=0.5 & all(y[0..6]<0.5))
            #    so teacher never pulls toxicity heads back up on polite risky queries while Head 7 keeps full KD!
            km = (is_be == 0).float().unsqueeze(-1).expand(-1, NUM_LABELS).clone()
            polite_haz = (lbls[:, 7] >= 0.5) & (lbls[:, :7].max(dim=1).values < 0.5)
            if polite_haz.any():
                km[polite_haz, :7] = 0.0
            if args.kd_weight > 0.0 and float(km.sum().item()) > 0.0:
                with torch.no_grad():
                    t_logits = None
                    for tm, tt, tw in zip(t_mods, t_toks, t_ws):
                        if tt is None:
                            t_ids, t_att = ids, att
                        else:
                            t_enc = tt(
                                batch["texts"],
                                padding=True,
                                truncation=True,
                                max_length=args.max_length,
                                pad_to_multiple_of=8,
                                return_token_type_ids=False,
                                return_tensors="pt",
                            )
                            t_ids = t_enc["input_ids"].to(device, non_blocking=True)
                            t_att = t_enc["attention_mask"].to(device, non_blocking=True)
                        tl = _teacher_logits(tm, t_ids, t_att, amp_dt)
                        t_logits = (tw * tl) if t_logits is None else (t_logits + tw * tl)
                T = args.kd_temp
                p_t = torch.sigmoid(t_logits / T)
                kl_mat = (
                    p_t * (F.logsigmoid(t_logits / T) - F.logsigmoid(logits / T))
                    + (1.0 - p_t) * (F.logsigmoid(-t_logits / T) - F.logsigmoid(-logits / T))
                ) * (T * T)
                kd_loss = (kl_mat * km).sum() / torch.clamp(km.sum(), min=1.0)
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
                        f"elapsed={(time.perf_counter()-t0)/60:.1f}m",
                        flush=True,
                    )
                run_loss = 0.0

                if global_step % eval_every == 0 or global_step == total_steps:
                    for tag, use_ema in (("raw", False), ("ema", True)):
                        bak = ema.swap_in(model) if use_ema else None
                        try:
                            vm = evaluate_val(model, val_loader, device, use_bf16)
                            print(f"[eval step={global_step} {tag}] {json.dumps(vm)}", flush=True)
                            if vm["selection_score"] > best_score:
                                best_score = float(vm["selection_score"])
                                best_vm = dict(vm)
                                best_step = global_step
                                model.save_pretrained(str(out_dir), safe_serialization=True)
                                tok.save_pretrained(str(out_dir))
                                _save_summary(best_step)
                                print(f"[ckpt] Saved best ({tag}) -> {out_dir} score={best_score:.5f}", flush=True)
                        finally:
                            if bak is not None:
                                ema.restore(model, bak)

    _save_summary(best_step)
    print(f"[train_tox_v3] COMPLETE best_step={best_step} val={json.dumps(best_vm)}", flush=True)


if __name__ == "__main__":
    main()
