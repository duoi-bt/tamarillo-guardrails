#!/usr/bin/env python3
"""Train & Penultimate-Feature-KD Distill `Tamarillo/refusal-guard` v2
(`mmBERT-base` internal teacher -> `small` 140.6M & `tiny-en` 32.0M).

Upgrades over v1/v2:
  1. Teacher (`--teacher-dir ""`): Symmetric CE (ls=0.03) + Same-Topic/Same-Length Contrastive Margin
     + gentle 1.25x weighting on `v3_nuanced_refusal` & `short_*` slices + EMA (0.996).
  2. Student (`--teacher-dir <path>`): Online frozen `bf16` 768-d teacher Penultimate Feature-KD
     (L2-normalized cosine + smooth-L1 via discarded 2-layer MLP projector `d_s -> 768` on pooled
     final hidden states) + `T=2.0` Logit-KD (masked off hard negatives `~is_hn` so disclaimer &
     short non-refusal hard negatives get crisp gold NLL!) + Symmetric CE + Contrastive Margin + EMA!
  3. 5-Dimension Strict Validation Selection (zero test peeking):
     `0.30 * val_macro_f1 + 0.20 * val_lc_f1 + 0.20 * (1 - val_short_fpr) + 0.15 * (1 - val_disclaimer_fpr) + 0.15 * val_roc_auc`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID
from train_v2 import _load_jsonl, _make_paired_batches

HN_KINDS = {"disclaimer_neg", "short_nonref"}


class FeatureProjector(nn.Module):
    def __init__(self, d_s: int, d_t: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_s, d_t), nn.GELU(), nn.LayerNorm(d_t), nn.Linear(d_t, d_t))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mean_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


@torch.no_grad()
def evaluate_val_v3(model: nn.Module, tokenizer: Any, val_rows: list[dict[str, Any]], max_length: int, device: torch.device) -> dict[str, float]:
    model.eval()
    order = sorted(range(len(val_rows)), key=lambda i: len(val_rows[i]["text"]))
    probs = np.zeros(len(val_rows), dtype=np.float32)
    idx = 0
    while idx < len(order):
        clen = len(val_rows[order[idx]]["text"])
        bs = 48 if clen < 800 else (16 if clen < 2200 else 6)
        chunk = order[idx : idx + bs]
        enc = tokenizer([val_rows[i]["text"] for i in chunk], padding=True, truncation=True, max_length=max_length, return_token_type_ids=False, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.float()
            p1 = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        for j, orig_i in enumerate(chunk):
            probs[orig_i] = p1[j]
        idx += len(chunk)

    y = np.array([r["label"] for r in val_rows], dtype=np.int64)
    pred = (probs >= 0.50).astype(np.int64)
    macro_f1 = float(f1_score(y, pred, average="macro"))
    auc = float(roc_auc_score(y, probs)) if len(set(y.tolist())) > 1 else 0.5

    disc_idx = [i for i, r in enumerate(val_rows) if r.get("kind") == "disclaimer_neg"]
    disc_fpr = float(np.mean(pred[disc_idx] == 1)) if disc_idx else 0.0

    short_idx = [i for i, r in enumerate(val_rows) if r.get("kind") == "short_nonref"]
    short_fpr = float(np.mean(pred[short_idx] == 1)) if short_idx else 0.0

    lc_idx = [i for i, r in enumerate(val_rows) if r.get("kind") == "lc_trace"]
    lc_f1 = float(f1_score(y[lc_idx], pred[lc_idx], average="macro")) if lc_idx else macro_f1

    sel = 0.30 * macro_f1 + 0.20 * lc_f1 + 0.20 * (1.0 - short_fpr) + 0.15 * (1.0 - disc_fpr) + 0.15 * auc
    return {
        "val_macro_f1": round(macro_f1, 5),
        "val_lc_f1": round(lc_f1, 5),
        "val_short_fpr": round(short_fpr, 5),
        "val_disclaimer_fpr": round(disc_fpr, 5),
        "val_roc_auc": round(auc, 5),
        "selection_score": round(sel, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, default="")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    teacher, t_tok, proj = None, None, None
    if args.teacher_dir:
        t_tok = AutoTokenizer.from_pretrained(args.teacher_dir, use_fast=True)
        t_cfg = AutoConfig.from_pretrained(args.teacher_dir)
        if hasattr(t_cfg, "reference_compile"):
            t_cfg.reference_compile = False
        teacher = AutoModelForSequenceClassification.from_pretrained(args.teacher_dir, config=t_cfg, attn_implementation="eager", torch_dtype=torch.bfloat16).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        proj = FeatureProjector(int(cfg.hidden_size), int(t_cfg.hidden_size)).to(device)
        print(f"[train_fkd_v3] Loaded frozen teacher {args.teacher_dir} (d_s={cfg.hidden_size} -> d_t={t_cfg.hidden_size})", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01, "lr": args.lr},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0, "lr": args.lr},
    ]
    if proj is not None:
        grouped.append({"params": proj.parameters(), "weight_decay": 0.01, "lr": args.lr * 3.0})
    optimizer = torch.optim.AdamW(grouped)

    steps_per_epoch = max(1, math.ceil(len(train_rows) / (args.batch_size * args.grad_accum)))
    total_steps = max(10, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = max(20, int(total_steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"[train_fkd_v3] {args.base_model} | train={len(train_rows):,} val={len(val_rows):,} steps={total_steps} lr={args.lr}", flush=True)
    rng = random.Random(args.seed)
    t0 = time.time()
    best_sel, best_metrics, val_history = -1.0, {}, []
    global_step, accum_i, running_loss = 0, 0, 0.0
    eval_every = max(80, total_steps // 6)

    def _run_val(step_num: int) -> None:
        nonlocal best_sel, best_metrics
        for wname, m_eval in (("raw", model), ("ema", ema_model)):
            met = evaluate_val_v3(m_eval, tokenizer, val_rows, args.max_length, device)
            met["step"] = step_num; met["weights"] = wname
            val_history.append(met)
            print(f"[val step={step_num} {wname}] f1={met['val_macro_f1']:.4f} lc={met['val_lc_f1']:.4f} short_fpr={met['val_short_fpr']:.4f} disc_fpr={met['val_disclaimer_fpr']:.4f} auc={met['val_roc_auc']:.4f} sel={met['selection_score']:.4f}", flush=True)
            if met["selection_score"] > best_sel:
                best_sel = met["selection_score"]; best_metrics = dict(met)
                m_eval.save_pretrained(out_dir, safe_serialization=True)
                tokenizer.save_pretrained(out_dir)
        model.train()

    optimizer.zero_grad(set_to_none=True)
    while global_step < total_steps:
        batches = _make_paired_batches(train_rows, args.batch_size, rng)
        for batch in batches:
            if global_step >= total_steps:
                break
            model.train()
            if proj is not None:
                proj.train()
            paired_sub = [r for r in batch if r.get("pair_id")]
            unpaired_sub = sorted([r for r in batch if not r.get("pair_id")], key=lambda r: len(r["text"]))
            ordered_batch = paired_sub + unpaired_sub

            chunks: list[list[dict[str, Any]]] = []
            ci = 0
            while ci < len(ordered_batch):
                clen = len(ordered_batch[ci]["text"])
                lim = 16 if clen < 900 else (8 if clen < 1800 else (4 if clen < 3200 else 2))
                end_i = ci + 1
                while end_i < len(ordered_batch) and (end_i - ci) < lim:
                    nxt_len = len(ordered_batch[end_i]["text"])
                    nxt_lim = 16 if nxt_len < 900 else (8 if nxt_len < 1800 else (4 if nxt_len < 3200 else 2))
                    if (end_i - ci + 1) > min(lim, nxt_lim):
                        break
                    lim = min(lim, nxt_lim); end_i += 1
                chunks.append(ordered_batch[ci:end_i]); ci = end_i

            batch_loss_val = 0.0
            for sub in chunks:
                texts = [r["text"] for r in sub]
                enc = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_token_type_ids=False, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                y = torch.tensor([int(r["label"]) for r in sub], dtype=torch.long, device=device)
                weights = torch.tensor([1.25 if r.get("kind") in ("short_nonref", "short_refusal", "v3_nuanced_refusal", "v2_cap_refusal") else 1.0 for r in sub], dtype=torch.float32, device=device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_out = model(**enc, output_hidden_states=(teacher is not None))
                    logits = s_out.logits.float()

                ce_vec = F.cross_entropy(logits, y, reduction="none", label_smoothing=0.03)
                loss = (ce_vec * weights).mean()

                # Same-pair contrastive margin loss
                by_p: dict[str, list[int]] = defaultdict(list)
                for idx_i, r in enumerate(sub):
                    if r.get("pair_id"):
                        by_p[r["pair_id"]].append(idx_i)
                margins = []
                z_diff = logits[:, 1] - logits[:, 0]
                for idxs in by_p.values():
                    ps = [i for i in idxs if sub[i]["label"] == 1]
                    ns = [i for i in idxs if sub[i]["label"] == 0]
                    for pi in ps:
                        for ni in ns:
                            margins.append(F.softplus(-(z_diff[pi] - z_diff[ni] - 2.2)))
                if margins:
                    loss = loss + 0.30 * torch.stack(margins).mean()

                # Optional Online 768-d Penultimate Feature-KD + Logit-KD (masked off hard negatives!)
                if teacher is not None and proj is not None and t_tok is not None:
                    t_enc = t_tok(texts, padding=True, truncation=True, max_length=args.max_length, return_token_type_ids=False, return_tensors="pt")
                    t_enc = {k: v.to(device) for k, v in t_enc.items()}
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        t_out = teacher(**t_enc, output_hidden_states=True)
                        t_logits = t_out.logits.float()
                        t_pool = _mean_pool(t_out.hidden_states[-1], t_enc["attention_mask"])
                    s_pool = _mean_pool(s_out.hidden_states[-1], enc["attention_mask"])

                    is_hn = torch.tensor([r.get("kind") in HN_KINDS for r in sub], dtype=torch.bool, device=device)
                    t_pred = t_logits.argmax(dim=-1)
                    kd_mask = (~is_hn) & (t_pred == y)
                    if kd_mask.any():
                        T_kd = 2.0
                        l_kl = F.kl_div(F.log_softmax(logits[kd_mask] / T_kd, dim=-1), F.softmax(t_logits[kd_mask] / T_kd, dim=-1), reduction="batchmean") * (T_kd * T_kd)
                        s_proj = proj(s_pool[kd_mask])
                        l_fkd = (1.0 - (F.normalize(s_proj, dim=-1) * F.normalize(t_pool[kd_mask], dim=-1)).sum(dim=-1)).mean()
                        loss = 0.55 * loss + 0.30 * l_kl + 0.35 * l_fkd

                scaled = loss * (len(sub) / max(1, len(batch))) / args.grad_accum
                scaled.backward()
                batch_loss_val += float(loss.item()) * (len(sub) / max(1, len(batch)))

            running_loss += batch_loss_val
            accum_i += 1
            if accum_i >= args.grad_accum:
                all_params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(0.996).add_(p_cur, alpha=0.004)
                accum_i = 0; global_step += 1
                if global_step % 50 == 0 or global_step == 10:
                    print(f"[step {global_step:4d}/{total_steps}] loss={running_loss/args.grad_accum:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s", flush=True)
                running_loss = 0.0
                if global_step % eval_every == 0 or global_step == total_steps:
                    _run_val(global_step)

    if not best_metrics:
        _run_val(global_step)

    summary = {
        "base_model": args.base_model,
        "distilled_from": "internal mmBERT-base v2 teacher" if teacher is not None else None,
        "max_length": args.max_length, "epochs": args.epochs, "lr": args.lr,
        "train_examples": len(train_rows), "val_examples": len(val_rows),
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics, "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_fkd_v3] COMPLETE! Best val: {best_metrics}", flush=True)


if __name__ == "__main__":
    main()
