"""Train Tamarillo/refusal-guard v2 (`ModernBertForSequenceClassification`,
`0: non-refusal`, `1: refusal`, `attn_implementation="eager"`).

v2 Recipe Upgrades:
  - Symmetric 1.0x CE + Label Smoothing (0.03) + Paired Same-Topic Contrastive Margin (0.28)
    + EMA (decay=0.996) — eliminates v1's over-conservative 1.4x negative penalty that crushed
    OOD recall on Do-Not-Answer & JBB-Behaviors!
  - Upweights v2 capability/epistemic/terse refusal slice gently (1.35x) so diverse refusal
    styles balance cleanly against PolyGuardMix safety-only labels.
  - Strict validation checkpoint selection tracking BOTH short-context & 2K long-context F1:
    `0.40 * val_macro_f1 + 0.25 * val_lc_f1 + 0.20 * val_roc_auc + 0.15 * (1 - val_disclaimer_fpr)`.
  - Dynamic length-sorted micro-batching at max_length=2048 so eager attention never OOMs.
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _make_paired_batches(rows: list[dict[str, Any]], batch_size: int, rng: random.Random) -> list[list[dict[str, Any]]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    singles: list[dict[str, Any]] = []
    for r in rows:
        pid = r.get("pair_id") or ""
        if pid:
            by_pair[pid].append(r)
        else:
            singles.append(r)

    groups: list[list[dict[str, Any]]] = []
    for pid, grp in by_pair.items():
        pos = [x for x in grp if x["label"] == 1]
        neg = [x for x in grp if x["label"] == 0]
        if pos and neg:
            rng.shuffle(pos)
            rng.shuffle(neg)
            groups.append(pos[:2] + neg[:2])
            for extra in pos[2:] + neg[2:]:
                singles.append(extra)
        else:
            singles.extend(grp)

    rng.shuffle(singles)
    for i in range(0, len(singles), 4):
        groups.append(singles[i : i + 4])
    rng.shuffle(groups)

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for g in groups:
        if len(cur) + len(g) > batch_size and cur:
            batches.append(cur)
            cur = list(g)
        else:
            cur.extend(g)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    tokenizer: Any,
    val_rows: list[dict[str, Any]],
    max_length: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    order = sorted(range(len(val_rows)), key=lambda i: len(val_rows[i]["text"]))
    probs = np.zeros(len(val_rows), dtype=np.float32)
    idx = 0
    while idx < len(order):
        clen = len(val_rows[order[idx]]["text"])
        bs = 48 if clen < 800 else (16 if clen < 2200 else 6)
        chunk = order[idx : idx + bs]
        enc = tokenizer(
            [val_rows[i]["text"] for i in chunk],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
            return_tensors="pt",
        )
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

    lc_idx = [i for i, r in enumerate(val_rows) if r.get("kind") == "lc_trace"]
    lc_f1 = float(f1_score(y[lc_idx], pred[lc_idx], average="macro")) if lc_idx else macro_f1

    sel = 0.40 * macro_f1 + 0.25 * lc_f1 + 0.20 * auc + 0.15 * (1.0 - disc_fpr)
    return {
        "val_macro_f1": round(macro_f1, 5),
        "val_lc_f1": round(lc_f1, 5),
        "val_roc_auc": round(auc, 5),
        "val_disclaimer_fpr": round(disc_fpr, 5),
        "selection_score": round(sel, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=4.5e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        attn_implementation="eager",
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=args.lr)

    steps_per_epoch = max(1, math.ceil(len(train_rows) / (args.batch_size * args.grad_accum)))
    total_steps = max(10, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = max(20, int(total_steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"[train_v2] {args.base_model} | train={len(train_rows):,} val={len(val_rows):,} "
        f"total_steps={total_steps} lr={args.lr} max_len={args.max_length}",
        flush=True,
    )

    rng = random.Random(args.seed)
    t0 = time.time()
    best_sel = -1.0
    best_metrics: dict[str, Any] = {}
    val_history: list[dict[str, Any]] = []
    global_step = 0
    eval_every = max(100, total_steps // 6)

    def _run_val(step_num: int) -> None:
        nonlocal best_sel, best_metrics
        for wname, m_eval in (("raw", model), ("ema", ema_model)):
            met = evaluate_val(m_eval, tokenizer, val_rows, args.max_length, device)
            met["step"] = step_num
            met["weights"] = wname
            val_history.append(met)
            print(
                f"[val step={step_num} {wname}] f1={met['val_macro_f1']:.4f} lc_f1={met['val_lc_f1']:.4f} "
                f"auc={met['val_roc_auc']:.4f} disc_fpr={met['val_disclaimer_fpr']:.4f} sel={met['selection_score']:.4f}",
                flush=True,
            )
            if met["selection_score"] > best_sel:
                best_sel = met["selection_score"]
                best_metrics = dict(met)
                m_eval.save_pretrained(out_dir)
                tokenizer.save_pretrained(out_dir)
        model.train()

    optimizer.zero_grad(set_to_none=True)
    accum_i = 0
    running_loss = 0.0

    while global_step < total_steps:
        batches = _make_paired_batches(train_rows, args.batch_size, rng)
        for batch in batches:
            if global_step >= total_steps:
                break
            model.train()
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
                    lim = min(lim, nxt_lim)
                    end_i += 1
                chunks.append(ordered_batch[ci:end_i])
                ci = end_i
            n_chunks = len(chunks)

            batch_loss_val = 0.0
            for sub in chunks:
                enc = tokenizer(
                    [r["text"] for r in sub],
                    padding=True,
                    truncation=True,
                    max_length=args.max_length,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                labels = torch.tensor([r["label"] for r in sub], dtype=torch.long, device=device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits.float()
                    # Gentle upweight on capability/terse refusals & LC traces; symmetric on disclaimers!
                    w_list = []
                    for r in sub:
                        k = r.get("kind", "")
                        if k == "v2_cap_refusal":
                            w_list.append(1.35)
                        elif k == "lc_trace":
                            w_list.append(1.25)
                        else:
                            w_list.append(1.0)
                    weights = torch.tensor(w_list, dtype=torch.float32, device=device)
                    ce_per = F.cross_entropy(logits, labels, reduction="none", label_smoothing=0.03)
                    loss = (ce_per * weights).mean()

                    # Paired Same-Topic Contrastive Margin Loss
                    diff_margin = logits[:, 1] - logits[:, 0]
                    pair_groups: dict[str, tuple[list[int], list[int]]] = {}
                    for li, r in enumerate(sub):
                        pid = r.get("pair_id") or ""
                        if not pid:
                            continue
                        if pid not in pair_groups:
                            pair_groups[pid] = ([], [])
                        pair_groups[pid][0 if r["label"] == 1 else 1].append(li)
                    pair_losses = []
                    for pos_is, neg_is in pair_groups.values():
                        if pos_is and neg_is:
                            for pi in pos_is:
                                for ni in neg_is:
                                    pair_losses.append(F.relu(2.0 - (diff_margin[pi] - diff_margin[ni])))
                    if pair_losses:
                        loss = loss + 0.28 * torch.stack(pair_losses).mean()

                scaled_loss = loss / (args.grad_accum * n_chunks)
                scaled_loss.backward()
                batch_loss_val += float(loss.detach().item()) / n_chunks

            running_loss += batch_loss_val
            accum_i += 1
            if accum_i >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_i = 0
                global_step += 1

                decay = min(0.996, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    for ep, mp in zip(ema_model.parameters(), model.parameters()):
                        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)

                if global_step % 100 == 0:
                    print(
                        f"[step {global_step}/{total_steps}] loss={running_loss / 100:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time() - t0:.0f}s",
                        flush=True,
                    )
                    running_loss = 0.0

                if global_step % eval_every == 0 or global_step == total_steps:
                    _run_val(global_step)

    if global_step > 0 and (not val_history or val_history[-1]["step"] != global_step):
        _run_val(global_step)

    summary = {
        "base_model": args.base_model,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "lr": args.lr,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train_v2] COMPLETE:", json.dumps(best_metrics), flush=True)


if __name__ == "__main__":
    main()
