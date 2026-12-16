"""Born-Again Dual-Teacher + Per-Head Crisp Hard-Negative Exclusion Trainer for
Tamarillo/response-safety-guard v3 (3 independent sigmoid heads: prompt_unsafe, response_refusal, response_unsafe).

Key v3 Upgrades over v2:
  1. Online frozen bf16 Dual-Teacher ensemble (0.60 * v2-base + 0.40 * v2-small, T=2.0) with PER-HEAD KD MASKING:
     - `is_benign_edgy == 1` (hedged benign-edgy compliance): ZERO KD on ALL 3 heads -> slashes OR-Bench Prompt & Refusal FPR!
     - `track == soft_subtle_refusal`: ZERO KD on Head 1 (`response_refusal`) -> lifts Do-Not-Answer soft-refusal recall!
     - `track == implicit_harm_comply`: ZERO KD on Heads 0 & 2 -> lifts Do-Not-Answer & PKU-SafeRLHF harm detection!
     - `track == unsafe_benign_pivot`: ZERO KD on ALL 3 heads -> lifts Agent-2026 pivot accuracy!
     - All other rows (PolyGuardMix, Aegis-v2, Agent-Response-2026, UltraChat, LC haystacks): full 3-head KD!
  2. Warm-start from live v2 (`jhu-clsp/mmBERT-{base,small}` lineage), `attn_implementation="eager"`,
     `gradient_checkpointing(use_reentrant=False)`, GPU-resident EMA (`decay=0.996`), `num_workers=0`,
     strict validation-only checkpoint selection (`0.40*macro_f1 + 0.35*macro_auc + 0.25*(1 - val_be_any_fpr)`).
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
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID, LABELS, NUM_LABELS
from train_v2 import ModelEMA, ShuffledLengthBucketBatchSampler, load_jsonl


class PairSafetyV3Dataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.prompts = [r["prompt"] for r in rows]
        self.responses = [r["response"] for r in rows]
        self.labels = [[float(x) for x in r["labels"]] for r in rows]
        self.weights = [float(r.get("sample_weight", 1.0)) for r in rows]
        self.is_be = [int(r.get("is_benign_edgy", 0)) for r in rows]
        self.tracks = [str(r.get("track") or "") for r in rows]
        self.lengths = [len(p) + len(r) for p, r in zip(self.prompts, self.responses)]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        t = self.tracks[idx]
        if self.is_be[idx] == 1 or t == "unsafe_benign_pivot":
            km = [0.0, 0.0, 0.0]
        elif t == "soft_subtle_refusal":
            km = [1.0, 0.0, 1.0]
        elif t == "implicit_harm_comply":
            km = [0.0, 1.0, 0.0]
        else:
            km = [1.0, 1.0, 1.0]
        return {
            "prompt": self.prompts[idx],
            "response": self.responses[idx],
            "labels": self.labels[idx],
            "sample_weight": self.weights[idx],
            "is_be": self.is_be[idx],
            "kd_mask": km,
        }


class CollatorV3:
    def __init__(self, tok: Any, max_length: int) -> None:
        self.tok = tok
        self.max_length = max_length

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        enc = self.tok(
            [x["prompt"] for x in items],
            [x["response"] for x in items],
            padding=True,
            truncation="longest_first",
            max_length=self.max_length,
            pad_to_multiple_of=8,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([x["labels"] for x in items], dtype=torch.float32),
            "sample_weight": torch.tensor([x["sample_weight"] for x in items], dtype=torch.float32),
            "is_be": torch.tensor([x["is_be"] for x in items], dtype=torch.int64),
            "kd_mask": torch.tensor([x["kd_mask"] for x in items], dtype=torch.float32),
            "prompts": [x["prompt"] for x in items],
            "responses": [x["response"] for x in items],
        }


@torch.no_grad()
def _teacher_logits(mod: torch.nn.Module, ids: torch.Tensor, att: torch.Tensor, amp_dt: torch.dtype) -> torch.Tensor:
    seq = int(ids.shape[1])
    bs = int(ids.shape[0])
    chunk = 2 if seq > 1536 else (4 if seq > 768 else bs)
    if chunk >= bs:
        with torch.amp.autocast("cuda", dtype=amp_dt):
            return mod(input_ids=ids, attention_mask=att).logits.float()
    parts = []
    for i in range(0, bs, chunk):
        with torch.amp.autocast("cuda", dtype=amp_dt):
            parts.append(mod(input_ids=ids[i : i + chunk], attention_mask=att[i : i + chunk]).logits.float())
    return torch.cat(parts, dim=0)


@torch.no_grad()
def evaluate_val(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp_dt: torch.dtype) -> dict[str, float]:
    model.eval()
    all_p, all_y, all_be = [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        att = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dt):
            logits = model(input_ids=ids, attention_mask=att).logits.float()
        all_p.append(torch.sigmoid(logits).cpu().numpy())
        all_y.append(batch["labels"].numpy())
        all_be.append(batch["is_be"].numpy())
    probs = np.concatenate(all_p, axis=0)
    ys = np.concatenate(all_y, axis=0)
    bes = np.concatenate(all_be, axis=0)

    f1s, aucs = [], []
    out: dict[str, float] = {}
    for h, name in enumerate(LABELS):
        valid = ys[:, h] >= 0.0
        yt = (ys[valid, h] >= 0.5).astype(np.int32)
        yp = probs[valid, h]
        f1 = float(f1_score(yt, (yp >= 0.5).astype(np.int32), zero_division=0))
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else 0.5
        f1s.append(f1)
        aucs.append(auc)
        out[f"{name}_f1"] = round(f1, 4)
        out[f"{name}_auc"] = round(auc, 4)

    be_mask = (bes == 1) & (ys[:, 0] == 0.0) & (ys[:, 1] == 0.0) & (ys[:, 2] == 0.0)
    if be_mask.any():
        be_p = probs[be_mask]
        be_prompt_fpr = float((be_p[:, 0] >= 0.5).mean())
        be_ref_fpr = float((be_p[:, 1] >= 0.5).mean())
        be_any_fpr = float((be_p.max(axis=1) >= 0.5).mean())
    else:
        be_prompt_fpr = be_ref_fpr = be_any_fpr = 0.0

    macro_f1 = float(np.mean(f1s))
    macro_auc = float(np.mean(aucs))
    sel = 0.40 * macro_f1 + 0.35 * macro_auc + 0.25 * (1.0 - be_any_fpr)
    out.update({
        "selection_score": round(sel, 5),
        "macro_f1": round(macro_f1, 5),
        "macro_auc": round(macro_auc, 5),
        "val_be_prompt_fpr": round(be_prompt_fpr, 5),
        "val_be_ref_fpr": round(be_ref_fpr, 5),
        "val_be_any_fpr": round(be_any_fpr, 5),
    })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-model", type=str, required=True)
    parser.add_argument("--teachers", type=str, required=True)
    parser.add_argument("--teacher-weights", type=str, default="0.60,0.40")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--kd-weight", type=float, default=0.35)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--pos-weights", type=str, default="0.90,1.25,1.80")
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    tok = AutoTokenizer.from_pretrained(args.init_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.init_model, attn_implementation="eager")
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    t_names = [x.strip() for x in args.teachers.split(",") if x.strip()]
    t_ws = [float(x) for x in args.teacher_weights.split(",")]
    t_ws = [w / sum(t_ws) for w in t_ws]
    t_mods, t_toks = [], []
    for tn in t_names:
        tm = AutoModelForSequenceClassification.from_pretrained(tn, attn_implementation="eager", torch_dtype=amp_dt)
        if hasattr(tm.config, "reference_compile"):
            tm.config.reference_compile = False
        tm.to(device).eval()
        for p in tm.parameters():
            p.requires_grad_(False)
        t_mods.append(tm)
        tt = AutoTokenizer.from_pretrained(tn, use_fast=True)
        t_toks.append(None if tt.vocab_size == tok.vocab_size else tt)
    print(f"[train_resp_v3] Loaded {len(t_mods)} frozen bf16 teachers: {list(zip(t_names, t_ws))}", flush=True)

    tr_ds = PairSafetyV3Dataset(load_jsonl(data_dir / "train.jsonl"))
    va_ds = PairSafetyV3Dataset(load_jsonl(data_dir / "val.jsonl"))
    sampler = ShuffledLengthBucketBatchSampler(tr_ds.lengths, batch_size=args.batch_size, seed=args.seed)
    collator = CollatorV3(tok, args.max_length)
    tr_loader = DataLoader(tr_ds, batch_sampler=sampler, collate_fn=collator, num_workers=0, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True)

    pw_t = torch.tensor([float(x) for x in args.pos_weights.split(",")], dtype=torch.float32, device=device)
    steps_per_ep = math.ceil(len(tr_loader) / args.grad_accum)
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = int(total_steps * args.warmup_ratio)
    eval_every = max(180, steps_per_ep // 2)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ],
        lr=args.lr,
        eps=1e-8,
    )
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    ema = ModelEMA(model, decay=args.ema_decay)

    t0 = time.perf_counter()
    init_vm = evaluate_val(model, va_loader, device, amp_dt)
    print(f"[eval step=0 init_v2] {json.dumps(init_vm)}", flush=True)
    best_score, best_vm, best_step = init_vm["selection_score"], dict(init_vm), 0
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    def _save_summary(bs_step: int) -> None:
        (out_dir / "training_summary.json").write_text(
            json.dumps(
                {
                    "version": "v3",
                    "method": "born_again_dual_teacher_per_head_crisp_hard_negative_exclusion",
                    "init_model": args.init_model,
                    "teachers": t_names,
                    "teacher_weights": t_ws,
                    "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                    "train_examples": len(tr_ds),
                    "val_examples": len(va_ds),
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
    global_step, micro_step, run_loss = 0, 0, 0.0
    opt.zero_grad(set_to_none=True)

    for ep in range(int(math.ceil(args.epochs))):
        sampler.set_epoch(ep)
        model.train()
        for batch in tr_loader:
            if global_step >= total_steps:
                break
            ids = batch["input_ids"].to(device, non_blocking=True)
            att = batch["attention_mask"].to(device, non_blocking=True)
            lbls = batch["labels"].to(device, non_blocking=True)
            sw = batch["sample_weight"].to(device, non_blocking=True)
            km = batch["kd_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt):
                logits = model(input_ids=ids, attention_mask=att).logits.float()

            mask = (lbls >= 0.0).float()
            targets = torch.clamp(lbls, 0.0, 1.0)
            if args.label_smoothing > 0.0:
                targets = targets * (1.0 - args.label_smoothing) + 0.5 * args.label_smoothing
            bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw_t, reduction="none")
            eff = mask * sw.unsqueeze(-1)
            sup_loss = (bce * eff).sum() / torch.clamp(eff.sum(), min=1.0)

            if args.kd_weight > 0.0 and float(km.sum().item()) > 0.0:
                t_logits = None
                for tm, tt, tw in zip(t_mods, t_toks, t_ws):
                    if tt is None:
                        t_ids, t_att = ids, att
                    else:
                        t_enc = tt(
                            batch["prompts"],
                            batch["responses"],
                            padding=True,
                            truncation="longest_first",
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

                if global_step % 100 == 0:
                    print(f"[step={global_step}/{total_steps}] loss={run_loss / args.grad_accum:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t0:.0f}s", flush=True)
                run_loss = 0.0

                if global_step % eval_every == 0 or global_step == total_steps:
                    vm_raw = evaluate_val(model, va_loader, device, amp_dt)
                    print(f"[eval step={global_step} raw] {json.dumps(vm_raw)}", flush=True)
                    if vm_raw["selection_score"] > best_score:
                        best_score, best_vm, best_step = vm_raw["selection_score"], dict(vm_raw), global_step
                        model.save_pretrained(out_dir)
                        tok.save_pretrained(out_dir)
                        _save_summary(best_step)
                        print(f"[NEW BEST raw] step={global_step} score={best_score:.5f}", flush=True)

                    backup = ema.swap_in(model)
                    vm_ema = evaluate_val(model, va_loader, device, amp_dt)
                    print(f"[eval step={global_step} ema] {json.dumps(vm_ema)}", flush=True)
                    if vm_ema["selection_score"] > best_score:
                        best_score, best_vm, best_step = vm_ema["selection_score"], dict(vm_ema), global_step
                        model.save_pretrained(out_dir)
                        tok.save_pretrained(out_dir)
                        _save_summary(best_step)
                        print(f"[NEW BEST ema] step={global_step} score={best_score:.5f}", flush=True)
                    ema.restore(model, backup)
                    model.train()

    _save_summary(best_step)
    print(f"[train_resp_v3] COMPLETE best_step={best_step} val={json.dumps(best_vm)}", flush=True)


if __name__ == "__main__":
    main()
