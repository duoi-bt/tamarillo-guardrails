"""Born-Again Dual-Teacher Grouped Multi-Hypothesis Zero-Shot & Multilingual NLI Trainer (v3).

Upgrades over v2:
  - Warm-starts from live Apache-2.0 Tamarillo v2 checkpoint (`--init-model`) with Step-0 baseline val check
  - Supports multi-teacher ensemble margin caching (`--teachers` + `--teacher-weights`, e.g.,
    0.60 * zeroshot-policy-guard-base v2 + 0.40 * zeroshot-policy-guard-small v2)
  - Trains with Hard Calibrated BCE + Listwise Group-Contrastive InfoNCE + MarginMSE +
    Batch Z-Score Logit-Standardized KL + Listwise Group Ranking KL + EMA (`decay=0.996`)
  - Strict validation checkpoint selection (zero test peeking).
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
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from schema import ID2LABEL, LABEL2ID, NUM_LABELS
from train_v2 import (
    _estimate_group_lengths,
    _pack_groups_into_batches,
    _precompute_teacher_margins,
    _update_ema,
    evaluate_groups,
    load_jsonl,
)


def _precompute_ensemble_margins(
    teachers: list[str],
    weights: list[float],
    groups: list[dict[str, Any]],
    max_length: int,
    device: str,
) -> list[list[float]]:
    w_sum = sum(weights)
    wn = [w / w_sum for w in weights]
    acc: list[list[float]] | None = None
    for t_dir, w in zip(teachers, wn):
        m = _precompute_teacher_margins(t_dir, groups, max_length, device)
        if acc is None:
            acc = [[w * x for x in row] for row in m]
        else:
            for gi in range(len(acc)):
                row_a, row_m = acc[gi], m[gi]
                for hi in range(len(row_a)):
                    row_a[hi] += w * row_m[hi]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert acc is not None
    return acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-model", type=str, required=True)
    parser.add_argument("--teachers", type=str, required=True, help="Comma-separated HF repos or dirs")
    parser.add_argument("--teacher-weights", type=str, default="0.60,0.40")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--target-pairs-per-step", type=int, default=160)
    parser.add_argument("--listwise-weight", type=float, default=0.30)
    parser.add_argument("--listwise-tau", type=float, default=0.50)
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_groups = load_jsonl(data_dir / "train_groups.jsonl")
    val_groups = load_jsonl(data_dir / "val_groups.jsonl")
    n_train_pairs = sum(len(g["hypotheses"]) for g in train_groups)
    print(f"[train_v3] Loaded train={len(train_groups):,} groups ({n_train_pairs:,} pairs), val={len(val_groups):,} groups", flush=True)

    t_list = [x.strip() for x in args.teachers.split(",") if x.strip()]
    t_weights = [float(x.strip()) for x in args.teacher_weights.split(",") if x.strip()]
    assert len(t_list) == len(t_weights), "teachers and teacher_weights length mismatch"
    teacher_margins = _precompute_ensemble_margins(t_list, t_weights, train_groups, args.max_length, device)

    tokenizer = AutoTokenizer.from_pretrained(args.init_model, use_fast=True)
    config = AutoConfig.from_pretrained(
        args.init_model,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification",
    )
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    if hasattr(config, "classifier_pooling"):
        config.classifier_pooling = "mean"

    model = AutoModelForSequenceClassification.from_pretrained(
        args.init_model,
        config=config,
        attn_implementation="eager",
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    lengths = _estimate_group_lengths(train_groups)
    rng = random.Random(args.seed)

    sample_batches = _pack_groups_into_batches(train_groups, lengths, random.Random(args.seed), shuffle=True)
    est_pairs_per_batch = max(1.0, n_train_pairs / max(1, len(sample_batches)))
    est_accum = max(1, round(args.target_pairs_per_step / est_pairs_per_batch))
    total_opt_steps = max(10, int(math.ceil((len(sample_batches) * args.epochs) / est_accum)))
    eval_every = max(150, total_opt_steps // 4)
    print(
        f"[train_v3] init={args.init_model} teachers={t_list} w={t_weights} "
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

    t_start = time.time()
    init_m = evaluate_groups(model, tokenizer, val_groups, args.max_length, device)
    init_m["step"] = 0
    init_m["weights"] = "init_v2"
    print(f"[eval step=0 init_v2] {json.dumps(init_m)}", flush=True)

    best_score = float(init_m["selection_score"])
    best_metrics: dict[str, Any] = dict(init_m)
    val_history: list[dict[str, Any]] = [init_m]
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    def _run_eval(step_num: int) -> None:
        nonlocal best_score, best_metrics
        for tag, mdl in (("raw", model), ("ema", ema_model)):
            m = evaluate_groups(mdl, tokenizer, val_groups, args.max_length, device)
            m["step"] = step_num
            m["weights"] = tag
            val_history.append(m)
            print(f"[eval step={step_num} {tag}] {json.dumps(m)}", flush=True)
            if m["selection_score"] > best_score:
                best_score = float(m["selection_score"])
                best_metrics = dict(m)
                mdl.save_pretrained(str(out_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(out_dir))
                print(f"[train_v3] NEW BEST ({tag}) selection_score={best_score:.5f} saved!", flush=True)
        model.train()

    n_full_epochs = int(math.ceil(args.epochs))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_pairs = 0
    running_loss = 0.0
    running_cnt = 0
    opt_step = 0

    for ep in range(n_full_epochs):
        batches = _pack_groups_into_batches(train_groups, lengths, rng, shuffle=True)
        max_b = len(batches)
        if ep == n_full_epochs - 1 and args.epochs < n_full_epochs:
            frac = args.epochs - (n_full_epochs - 1)
            max_b = max(1, int(len(batches) * frac))

        for bi, b_idxs in enumerate(batches[:max_b]):
            prems, hyps, lbls, t_z_list = [], [], [], []
            mc_slices: list[tuple[int, int]] = []
            for gi in b_idxs:
                g = train_groups[gi]
                st = len(prems)
                for h, l in zip(g["hypotheses"], g["labels"]):
                    prems.append(g["premise"])
                    hyps.append(h)
                    lbls.append(int(l))
                en = len(prems)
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
            z_t = torch.tensor(t_z_list, dtype=torch.float32, device=device)

            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                logits = model(**enc).logits
            logits32 = logits.float()
            z_s = logits32[:, 0] - logits32[:, 1]

            loss_ce = F.cross_entropy(logits32, y)
            if mc_slices:
                lw_losses = [
                    F.cross_entropy((z_s[st:en] / args.listwise_tau).unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))
                    for st, en in mc_slices
                ]
                loss_lw = torch.stack(lw_losses).mean()
            else:
                loss_lw = logits32.new_tensor(0.0)
            loss_hard = loss_ce + args.listwise_weight * loss_lw

            # Born-Again Dual-Teacher MarginMSE + Z-Score Logit-Standardized KL + Listwise Ranking KL
            loss_mse = F.smooth_l1_loss(z_s, z_t, beta=1.0)
            if z_s.numel() >= 4:
                zs_std = (z_s - z_s.mean()) / (z_s.std(unbiased=False) + 1e-5)
                zt_std = (z_t - z_t.mean()) / (z_t.std(unbiased=False) + 1e-5)
                t_kl = 2.0
                s_2 = torch.stack([zs_std / t_kl, -zs_std / t_kl], dim=-1)
                t_2 = torch.stack([zt_std / t_kl, -zt_std / t_kl], dim=-1)
                loss_zkl = F.kl_div(F.log_softmax(s_2, dim=-1), F.softmax(t_2, dim=-1), reduction="batchmean") * (t_kl * t_kl)
            else:
                loss_zkl = logits32.new_tensor(0.0)

            if mc_slices:
                t_lw = 1.5
                lkl_list = [
                    F.kl_div(
                        F.log_softmax(z_s[st:en] / t_lw, dim=-1),
                        F.softmax(z_t[st:en] / t_lw, dim=-1),
                        reduction="sum",
                    ) * (t_lw * t_lw)
                    for st, en in mc_slices
                ]
                loss_lkl = torch.stack(lkl_list).mean()
            else:
                loss_lkl = logits32.new_tensor(0.0)

            # Emphasize hard labels slightly more (0.55) so new 15-lang NLI & clause-entailment data drives strong gains!
            loss = 0.55 * loss_hard + 0.25 * loss_mse + 0.12 * loss_zkl + 0.08 * loss_lkl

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
                        f"[train_v3] ep={ep+1}/{n_full_epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t_start:.0f}s",
                        flush=True,
                    )
                    running_loss, running_cnt = 0.0, 0

                if opt_step % eval_every == 0:
                    _run_eval(opt_step)

    _run_eval(opt_step)

    summary = {
        "version": "v3",
        "method": "born_again_dual_teacher_15lang_nli_clause_entailment",
        "init_model": args.init_model,
        "teachers": t_list,
        "teacher_weights": t_weights,
        "pooling": "mean",
        "attn_implementation": "eager",
        "max_length": args.max_length,
        "epochs": args.epochs,
        "lr": args.lr,
        "listwise_weight": args.listwise_weight,
        "train_groups": len(train_groups),
        "train_pairs": n_train_pairs,
        "val_groups": len(val_groups),
        "train_runtime_sec": round(time.time() - t_start, 1),
        "init_val_metrics": init_m,
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_v3] COMPLETE! Best={json.dumps(best_metrics)}", flush=True)


if __name__ == "__main__":
    main()
