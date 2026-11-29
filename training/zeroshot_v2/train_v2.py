"""Grouped Multi-Hypothesis NLI & Zero-Shot Trainer + Listwise Logit-Standardized Distiller (v2).

Innovations over v1:
  - ModernBERT `attn_implementation="eager"` + `classifier_pooling="mean"` + `gradient_checkpointing(use_reentrant=False)`
  - Preserves grouped multi-hypothesis structure `(premise, [h_pos, h_neg_1, ..., h_neg_K])` in every microbatch
  - Dual Hard Objective: Calibrated Pointwise Binary CE + Listwise Group-Contrastive InfoNCE (tau=0.5, weight=0.35)
  - 2026 Student Distillation (`--teacher-dir`): caches cross-tokenizer-invariant teacher margins `z_t = logit_ent - logit_not_ent`
    once on GPU, then trains student with Hard + MarginMSE + Z-Score Logit-Standardized KL + Listwise Group Ranking KL!
  - EMA (`decay=0.996`) + strict validation selection combining `val_group_acc`, `val_roc_auc`, and `val_macro_f1`.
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
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID, NUM_LABELS


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _max_pairs_for_len(tok_len: int) -> int:
    if tok_len <= 192:
        return 48
    if tok_len <= 384:
        return 32
    if tok_len <= 768:
        return 16
    if tok_len <= 1536:
        return 8
    return 4


def _pack_groups_into_batches(
    groups: list[dict[str, Any]],
    lengths: list[int],
    rng: random.Random,
    shuffle: bool = True,
) -> list[list[int]]:
    """Length-bucketed group packing so every group stays intact inside a single microbatch with minimal padding."""
    order = list(range(len(groups)))
    if shuffle:
        # Sort by length + small jitter so groups of similar length pack cleanly without identical epoch order
        order.sort(key=lambda idx: lengths[idx] + rng.randint(-32, 32))
    else:
        order.sort(key=lambda idx: lengths[idx])

    batches: list[list[int]] = []
    cur: list[int] = []
    cur_pairs = 0
    cur_max_len = 0
    for idx in order:
        n_p = len(groups[idx]["hypotheses"])
        L = lengths[idx]
        new_max = max(cur_max_len, L)
        cap = _max_pairs_for_len(new_max)
        if cur and (cur_pairs + n_p > cap):
            batches.append(cur)
            cur = [idx]
            cur_pairs = n_p
            cur_max_len = L
        else:
            cur.append(idx)
            cur_pairs += n_p
            cur_max_len = new_max
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def _estimate_group_lengths(groups: list[dict[str, Any]]) -> list[int]:
    # Fast character-based upper-bound token estimate (~3.2 chars/tok + hypothesis)
    out = []
    for g in groups:
        p_len = len(g["premise"])
        h_max = max(len(h) for h in g["hypotheses"])
        out.append(min(3584, max(32, int((p_len + h_max) / 3.0) + 16)))
    return out


def _precompute_teacher_margins(
    teacher_dir: str,
    groups: list[dict[str, Any]],
    max_length: int,
    device: str,
) -> list[list[float]]:
    """Compute signed teacher entailment margins `z_t = logit_ent - logit_not_ent` for every pair in every group."""
    t0 = time.time()
    print(f"[kd] Loading teacher from {teacher_dir} ...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_dir, use_fast=True)
    t_mod = AutoModelForSequenceClassification.from_pretrained(teacher_dir, attn_implementation="eager")
    if hasattr(t_mod.config, "reference_compile"):
        t_mod.config.reference_compile = False
    t_mod.to(device).eval()

    # Flatten all pairs, sort by char length for ultra-fast GPU inference
    flat_p, flat_h, flat_meta = [], [], []
    for gi, g in enumerate(groups):
        for hi, h in enumerate(g["hypotheses"]):
            flat_p.append(g["premise"])
            flat_h.append(h)
            flat_meta.append((gi, hi, len(g["premise"]) + len(h)))

    order = sorted(range(len(flat_p)), key=lambda i: flat_meta[i][2])
    margins_flat = np.zeros(len(flat_p), dtype=np.float32)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    i = 0
    n = len(order)
    with torch.no_grad():
        while i < n:
            # Determine batch size conservatively from the LONGEST item in the batch (never the shortest!)
            cand_bs = 64
            for test_bs in (64, 32, 16, 8, 4, 2, 1):
                end_idx = min(n - 1, i + test_bs - 1)
                max_ch = flat_meta[order[end_idx]][2]
                if max_ch <= 450:
                    cand_bs = min(test_bs, 64)
                    break
                if max_ch <= 1100 and test_bs <= 32:
                    cand_bs = test_bs
                    break
                if max_ch <= 2400 and test_bs <= 12:
                    cand_bs = test_bs
                    break
                if max_ch <= 5000 and test_bs <= 4:
                    cand_bs = test_bs
                    break
                if max_ch <= 9000 and test_bs <= 2:
                    cand_bs = test_bs
                    break
                if test_bs == 1:
                    cand_bs = 1
            idxs = order[i : i + cand_bs]
            try:
                enc = t_tok(
                    [flat_p[k] for k in idxs],
                    [flat_h[k] for k in idxs],
                    padding=True,
                    truncation="only_first",
                    max_length=max_length,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                    logits = t_mod(**enc).logits.float()
                z = (logits[:, 0] - logits[:, 1]).cpu().numpy()
                for k, zv in zip(idxs, z):
                    margins_flat[k] = float(zv)
                del enc, logits
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for k in idxs:
                    enc1 = t_tok(
                        [flat_p[k]],
                        [flat_h[k]],
                        truncation="only_first",
                        max_length=max_length,
                        return_token_type_ids=False,
                        return_tensors="pt",
                    )
                    enc1 = {kk: vv.to(device) for kk, vv in enc1.items()}
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                        lg1 = t_mod(**enc1).logits.float()
                    margins_flat[k] = float((lg1[0, 0] - lg1[0, 1]).cpu().item())
                    del enc1, lg1
            i += len(idxs)
            if (i % 8000) < len(idxs) or i >= n:
                print(f"[kd] Teacher cached {min(i, n):,}/{n:,} pairs ({time.time() - t0:.1f}s)", flush=True)

    del t_mod, t_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out: list[list[float]] = [[] for _ in range(len(groups))]
    for k, (gi, _hi, _cl) in enumerate(flat_meta):
        out[gi].append(float(margins_flat[k]))
    print(f"[kd] Teacher margin cache ready in {time.time() - t0:.1f}s", flush=True)
    return out


@torch.no_grad()
def evaluate_groups(
    model: torch.nn.Module,
    tokenizer: Any,
    val_groups: list[dict[str, Any]],
    max_length: int,
    device: str,
) -> dict[str, float]:
    model.eval()
    lengths = _estimate_group_lengths(val_groups)
    batches = _pack_groups_into_batches(val_groups, lengths, random.Random(0), shuffle=False)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    all_y, all_p, all_pred = [], [], []
    mc_correct, mc_total = 0, 0
    lc_y, lc_p = [], []

    for b_idxs in batches:
        prems, hyps = [], []
        slices = []
        for gi in b_idxs:
            g = val_groups[gi]
            st = len(prems)
            for h in g["hypotheses"]:
                prems.append(g["premise"])
                hyps.append(h)
            slices.append((gi, st, len(prems)))
        enc = tokenizer(
            prems,
            hyps,
            padding=True,
            truncation="only_first",
            max_length=max_length,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
            logits = model(**enc).logits.float()
        probs_ent = F.softmax(logits, dim=-1)[:, 0].cpu().numpy()
        margins = (logits[:, 0] - logits[:, 1]).cpu().numpy()

        for gi, st, en in slices:
            g = val_groups[gi]
            lbls = g["labels"]
            ps = probs_ent[st:en]
            ms = margins[st:en]
            for l, p in zip(lbls, ps):
                y_ent = 1 if int(l) == 0 else 0
                all_y.append(y_ent)
                all_p.append(float(p))
                all_pred.append(1 if p >= 0.5 else 0)
                if g.get("source") == "long_context_haystack":
                    lc_y.append(y_ent)
                    lc_p.append(float(p))
            if g.get("is_multiclass") and len(lbls) >= 2 and lbls[0] == 0:
                mc_total += 1
                if int(np.argmax(ms)) == 0:
                    mc_correct += 1

    auc = float(roc_auc_score(all_y, all_p)) if len(set(all_y)) == 2 else 0.0
    mf1 = float(f1_score(all_y, all_pred, average="macro", zero_division=0))
    grp_acc = float(mc_correct / max(1, mc_total))
    lc_auc = float(roc_auc_score(lc_y, lc_p)) if len(set(lc_y)) == 2 else auc
    sel = 0.45 * grp_acc + 0.35 * auc + 0.20 * mf1
    return {
        "val_group_acc": round(grp_acc, 5),
        "val_roc_auc": round(auc, 5),
        "val_macro_f1": round(mf1, 5),
        "val_lc_auc": round(lc_auc, 5),
        "selection_score": round(sel, 5),
    }


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, default="", help="Optional Apache-2.0 base v2 teacher for Listwise + Margin KD")
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--target-pairs-per-step", type=int, default=128)
    parser.add_argument("--listwise-weight", type=float, default=0.35)
    parser.add_argument("--listwise-tau", type=float, default=0.50)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--pooling", type=str, choices=["mean", "cls"], default="mean")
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_groups = load_jsonl(data_dir / "train_groups.jsonl")
    val_groups = load_jsonl(data_dir / "val_groups.jsonl")
    n_train_pairs = sum(len(g["hypotheses"]) for g in train_groups)
    print(f"[train_v2] Loaded train={len(train_groups):,} groups ({n_train_pairs:,} pairs), val={len(val_groups):,} groups", flush=True)

    teacher_margins: list[list[float]] | None = None
    if args.teacher_dir:
        teacher_margins = _precompute_teacher_margins(args.teacher_dir, train_groups, args.max_length, device)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    config = AutoConfig.from_pretrained(
        args.base_model,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification",
    )
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    if hasattr(config, "classifier_pooling"):
        config.classifier_pooling = args.pooling

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        config=config,
        attn_implementation="eager",
        ignore_mismatched_sizes=True,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    lengths = _estimate_group_lengths(train_groups)
    rng = random.Random(args.seed)

    # Estimate optimizer steps for cosine schedule
    sample_batches = _pack_groups_into_batches(train_groups, lengths, random.Random(args.seed), shuffle=True)
    est_pairs_per_batch = max(1.0, n_train_pairs / max(1, len(sample_batches)))
    est_accum = max(1, round(args.target_pairs_per_step / est_pairs_per_batch))
    total_opt_steps = max(10, int(math.ceil((len(sample_batches) * args.epochs) / est_accum)))
    eval_every = max(100, total_opt_steps // max(4, int(round(args.epochs * 2))))
    print(
        f"[train_v2] base={args.base_model} pooling={args.pooling} kd={bool(teacher_margins)} "
        f"batches/ep={len(sample_batches):,} ~accum={est_accum} total_steps={total_opt_steps:,} eval_every={eval_every}",
        flush=True,
    )

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    opt_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(opt_groups, lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_opt_steps), total_opt_steps)

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    val_history: list[dict[str, Any]] = []
    opt_step = 0
    t_start = time.time()

    def _run_eval(step_num: int) -> None:
        nonlocal best_score, best_metrics
        for tag, mdl in (("raw", model), ("ema", ema_model)):
            m = evaluate_groups(mdl, tokenizer, val_groups, args.max_length, device)
            m["step"] = step_num
            m["weights"] = tag
            val_history.append(m)
            print(f"[eval step={step_num} {tag}] {json.dumps(m)}", flush=True)
            if m["selection_score"] > best_score:
                best_score = m["selection_score"]
                best_metrics = dict(m)
                mdl.save_pretrained(str(out_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(out_dir))
                print(f"[train_v2] NEW BEST ({tag}) selection_score={best_score:.5f} saved!", flush=True)
        model.train()

    n_full_epochs = int(math.ceil(args.epochs))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_pairs = 0
    running_loss = 0.0
    running_cnt = 0

    for ep in range(n_full_epochs):
        batches = _pack_groups_into_batches(train_groups, lengths, rng, shuffle=True)
        max_b = len(batches)
        if ep == n_full_epochs - 1 and args.epochs < n_full_epochs:
            frac = args.epochs - (n_full_epochs - 1)
            max_b = max(1, int(len(batches) * frac))

        for bi, b_idxs in enumerate(batches[:max_b]):
            prems, hyps, lbls = [], [], []
            t_z_list = []
            mc_slices: list[tuple[int, int]] = []
            for gi in b_idxs:
                g = train_groups[gi]
                st = len(prems)
                for h, l in zip(g["hypotheses"], g["labels"]):
                    prems.append(g["premise"])
                    hyps.append(h)
                    lbls.append(int(l))
                en = len(prems)
                if teacher_margins is not None:
                    t_z_list.extend(teacher_margins[gi])
                if g.get("is_multiclass") and (en - st) >= 2 and g["labels"][0] == 0:
                    mc_slices.append((st, en))

            enc = tokenizer(
                prems,
                hyps,
                padding=True,
                truncation="only_first",
                max_length=args.max_length,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            y = torch.tensor(lbls, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                logits = model(**enc).logits
            logits32 = logits.float()
            z_s = logits32[:, 0] - logits32[:, 1]

            # 1. Hard pointwise calibrated BCE + Listwise Group-Contrastive InfoNCE
            loss_ce = F.cross_entropy(logits32, y)
            if mc_slices:
                lw_losses = []
                for st, en in mc_slices:
                    lw_losses.append(F.cross_entropy((z_s[st:en] / args.listwise_tau).unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device)))
                loss_lw = torch.stack(lw_losses).mean()
            else:
                loss_lw = logits32.new_tensor(0.0)
            loss_hard = loss_ce + args.listwise_weight * loss_lw

            # 2. Optional 2026 Student KD (MarginMSE + Z-Score Logit-Standardized KL + Listwise Ranking KL)
            if teacher_margins is not None:
                z_t = torch.tensor(t_z_list, dtype=torch.float32, device=device)
                # Pointwise MarginMSE (smooth L1 on clamped margins for outlier stability)
                loss_mse = F.smooth_l1_loss(z_s, z_t, beta=1.0)
                # Batch Z-score standardized binary KL (bridges 308M -> 32M/141M capacity gap!)
                if z_s.numel() >= 4:
                    zs_std = (z_s - z_s.mean()) / (z_s.std(unbiased=False) + 1e-5)
                    zt_std = (z_t - z_t.mean()) / (z_t.std(unbiased=False) + 1e-5)
                    t_kl = 2.0
                    s_2 = torch.stack([zs_std / t_kl, -zs_std / t_kl], dim=-1)
                    t_2 = torch.stack([zt_std / t_kl, -zt_std / t_kl], dim=-1)
                    loss_zkl = F.kl_div(F.log_softmax(s_2, dim=-1), F.softmax(t_2, dim=-1), reduction="batchmean") * (t_kl * t_kl)
                else:
                    loss_zkl = logits32.new_tensor(0.0)
                # Listwise Ranking KL over competing hypotheses within each group
                if mc_slices:
                    lkl_list = []
                    t_lw = 1.5
                    for st, en in mc_slices:
                        lkl_list.append(
                            F.kl_div(
                                F.log_softmax(z_s[st:en] / t_lw, dim=-1),
                                F.softmax(z_t[st:en] / t_lw, dim=-1),
                                reduction="sum",
                            ) * (t_lw * t_lw)
                        )
                    loss_lkl = torch.stack(lkl_list).mean()
                else:
                    loss_lkl = logits32.new_tensor(0.0)
                loss = 0.45 * loss_hard + 0.30 * loss_mse + 0.15 * loss_zkl + 0.10 * loss_lkl
            else:
                loss = loss_hard

            # Scale loss proportionally to microbatch size vs target step size
            scale = len(lbls) / float(args.target_pairs_per_step)
            (loss * scale).backward()
            accum_pairs += len(lbls)
            running_loss += float(loss.detach().cpu())
            running_cnt += 1

            if accum_pairs >= args.target_pairs_per_step or (bi == max_b - 1):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                _update_ema(ema_model, model, args.ema_decay)
                opt_step += 1
                accum_pairs = 0

                if opt_step % 150 == 0:
                    avg_l = running_loss / max(1, running_cnt)
                    print(
                        f"[train_v2] ep={ep+1}/{n_full_epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t_start:.0f}s",
                        flush=True,
                    )
                    running_loss, running_cnt = 0.0, 0

                if opt_step % eval_every == 0:
                    _run_eval(opt_step)

    _run_eval(opt_step)

    summary = {
        "base_model": args.base_model,
        "distilled_from": "Tamarillo/zeroshot-policy-guard-base" if args.teacher_dir else None,
        "pooling": args.pooling,
        "attn_implementation": "eager",
        "max_length": args.max_length,
        "epochs": args.epochs,
        "lr": args.lr,
        "listwise_weight": args.listwise_weight,
        "train_groups": len(train_groups),
        "train_pairs": n_train_pairs,
        "val_groups": len(val_groups),
        "train_runtime_sec": round(time.time() - t_start, 1),
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_v2] COMPLETE! Best={json.dumps(best_metrics)}", flush=True)


if __name__ == "__main__":
    main()
