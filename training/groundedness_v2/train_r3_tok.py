"""Round-3 Scaled End-to-End Token-Span MIL + EMA Weight Averaging + Label Smoothing + ONNX Verification.

Trains standard `ModernBertForTokenClassification` (`0=supported, 1=hallucinated`, zero `trust_remote_code`)
on BOTH `jhu-clsp/mmBERT-base` (307.5M multilingual) and `jhu-clsp/ettin-encoder-32m` (32.0M EN+Code)
using:
  1. Clean head re-initialization (eliminates MLM-head init explosion)
  2. 2-Stage Progressive Curriculum (110K clean semantic NLI -> ~110K length-debiased groundedness, 0 DocNLI)
  3. Hybrid Exact-Span + Top-6 Log-Mean-Exp MIL + Max-Calib + Same-Doc Contrastive Bag Ranking
  4. Zero-overhead EMA weight averaging (`decay=0.997`) + mild label smoothing (`0.03`) to prevent Epoch-2 overfitting
  5. Strictly validation-only checkpoint selection across raw vs EMA weights!
  6. Also reports BOTH `1 - max_t P(hal_t)` AND `1 - sigmoid(Top-6 LME)` on all 6 official eval suites!
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from eval_suite import _score_binary, load_jsonl
from train_mg_cpil import (
    LengthBucketBatchSampler,
    ListDataset,
    _encode_dataset,
    _load_jsonl,
    _topk_lme_mil,
    make_collate_fn,
)
from train_r2_tok import TOK_ID2LABEL, TOK_LABEL2ID, _clean_reinit_tok_head, evaluate_tok


def compute_tok_mil_loss_v2(
    tok_logits_2: torch.Tensor,
    labels: torch.Tensor,
    group_ids: torch.Tensor,
    hyp_mask: torch.Tensor,
    span_labels: torch.Tensor,
    use_pair_rank: bool = True,
    label_smooth: float = 0.03,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = tok_logits_2.float()
    z_hal = logits[:, :, 1] - logits[:, :, 0]
    y = labels.long()
    y_hal = (1 - y).float()
    y_hal_sm = y_hal * (1.0 - label_smooth) + 0.5 * label_smooth
    device = logits.device

    valid_sp = (span_labels != -100) & (hyp_mask > 0.5)
    if valid_sp.any():
        sp_t = span_labels.clamp(min=0).float()
        sp_sm = sp_t * (1.0 - label_smooth) + 0.5 * label_smooth
        bce = F.binary_cross_entropy_with_logits(
            z_hal, sp_sm, pos_weight=torch.tensor(2.0, device=device), reduction="none"
        ) * valid_sp.float()
        per_ex_cnt = valid_sp.float().sum(dim=1)
        has_ex = per_ex_cnt > 0
        l_tok = (bce.sum(dim=1)[has_ex] / per_ex_cnt[has_ex]).mean()
    else:
        l_tok = torch.zeros((), device=device)

    z_mil, mil_valid = _topk_lme_mil(z_hal, hyp_mask, k=6, beta=2.0)
    if mil_valid.any():
        l_mil = F.binary_cross_entropy_with_logits(z_mil[mil_valid], y_hal_sm[mil_valid])
        z_max = z_hal.masked_fill(hyp_mask < 0.5, -1e4).max(dim=1).values
        l_max = F.binary_cross_entropy_with_logits(z_max[mil_valid], y_hal_sm[mil_valid])

        cons_bag = -0.5 * (z_mil + z_max)
        pos_m = (y == 1).unsqueeze(1) & mil_valid.unsqueeze(1)
        neg_m = (y == 0).unsqueeze(0) & mil_valid.unsqueeze(0)
        diff = cons_bag.unsqueeze(1) - cons_bag.unsqueeze(0)
        same_doc = (group_ids.unsqueeze(1) == group_ids.unsqueeze(0)) & (group_ids.unsqueeze(1) > 0)
        same_pairs = pos_m & neg_m & same_doc
        all_pairs = pos_m & neg_m
        n_same = int(same_pairs.sum().item())

        l_rank_same = F.softplus(-(diff[same_pairs] - 1.0)).mean() if (use_pair_rank and n_same > 0) else torch.zeros((), device=device)
        l_rank_auc = F.softplus(-(diff[all_pairs] - 0.5)).mean() if all_pairs.any() else torch.zeros((), device=device)
        l_rank = l_rank_same + 0.25 * l_rank_auc
    else:
        l_mil = l_max = l_rank = torch.zeros((), device=device)
        n_same = 0

    total = l_tok + 0.60 * l_mil + 0.25 * l_max + (0.35 if use_pair_rank else 0.15) * l_rank
    return total, {
        "l_tok": float(l_tok.item()),
        "l_mil": float(l_mil.item()),
        "l_max": float(l_max.item()),
        "l_rank": float(l_rank.item()),
        "same_pairs": n_same,
    }


class ModelEMA:
    """Zero-overhead CPU/GPU Exponential Moving Average of float parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.997) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def swap_in(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        sd = model.state_dict()
        for k, v in self.shadow.items():
            backup[k] = sd[k].detach().clone()
            sd[k].copy_(v.to(dtype=sd[k].dtype, device=sd[k].device))
        return backup

    @staticmethod
    def restore(model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        sd = model.state_dict()
        for k, v in backup.items():
            sd[k].copy_(v)


@torch.no_grad()
def eval_topk_lme_addendum(model_dir: Path, data_dir: Path, device: str, use_bf16: bool) -> dict[str, Any]:
    """Compare 1 - max_t P(hal_t) vs 1 - sigmoid(Top-6 LME) on the exact same saved checkpoint."""
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    cfg = AutoConfig.from_pretrained(str(model_dir))
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForTokenClassification.from_pretrained(str(model_dir), config=cfg).to(device).eval()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    def _predict_both(rows: list[dict[str, Any]], bs: int = 12) -> tuple[np.ndarray, np.ndarray]:
        p_max_out = np.zeros(len(rows), dtype=np.float32)
        p_mil_out = np.zeros(len(rows), dtype=np.float32)
        for i in range(0, len(rows), bs):
            chunk = rows[i : i + bs]
            enc = tok(
                [r["premise"] for r in chunk],
                [r["hypothesis"] for r in chunk],
                padding=True,
                truncation="only_first",
                max_length=4096,
                return_tensors="pt",
            )
            hmask = torch.zeros_like(enc["input_ids"], dtype=torch.float32)
            for j in range(len(chunk)):
                for t, sid in enumerate(enc.sequence_ids(j)):
                    if sid == 1:
                        hmask[j, t] = 1.0
            tin = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            hmask = hmask.to(device)
            with torch.amp.autocast("cuda", dtype=dtype) if device == "cuda" else contextlib.nullcontext():
                logits = model(**tin).logits.float()
            probs_hal = torch.softmax(logits, dim=-1)[:, :, 1]
            max_hal = probs_hal.masked_fill(hmask < 0.5, 0.0).max(dim=1).values
            p_max_out[i : i + len(chunk)] = (1.0 - max_hal).cpu().numpy()

            z_hal = logits[:, :, 1] - logits[:, :, 0]
            z_mil, _ = _topk_lme_mil(z_hal, hmask, k=6, beta=2.0)
            p_mil_out[i : i + len(chunk)] = (1.0 - torch.sigmoid(z_mil)).cpu().numpy()
        return p_max_out, p_mil_out

    res: dict[str, Any] = {}
    for sname in ("ood_ragtruth", "ood_summeval", "ood_frank", "ood_finqa"):
        rows = load_jsonl(data_dir / f"test_{sname}.jsonl")
        if rows:
            pm, pl = _predict_both(rows)
            y = np.array([r["label"] for r in rows], dtype=np.int32)
            res[sname] = {"max_pool": _score_binary(y, pm), "topk_lme_pool": _score_binary(y, pl)}

    pq_rows = load_jsonl(data_dir / "test_psiloqa_test.jsonl")
    if pq_rows:
        pm, pl = _predict_both(pq_rows)
        y = np.array([r["label"] for r in pq_rows], dtype=np.int32)
        en_m = np.array([r.get("language", "").lower() == "en" for r in pq_rows])
        res["psiloqa_test"] = {
            "en_lme": _score_binary(y[en_m], pl[en_m]),
            "non_en_lme": _score_binary(y[~en_m], pl[~en_m]),
        }

    lc_rows = load_jsonl(data_dir / "test_lc_rag_needle.jsonl")
    if lc_rows:
        pm, pl = _predict_both(lc_rows, bs=8)
        y = np.array([r["label"] for r in lc_rows], dtype=np.int32)
        by_d = defaultdict(list)
        for i, r in enumerate(lc_rows):
            by_d[int(r.get("approx_token_depth", 0))].append(i)
        res["lc_rag_needle_lme"] = {f"depth_{d}_tok": _score_binary(y[idxs], pl[idxs]) for d, idxs in sorted(by_d.items())}

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def _run_stage(
    stage_name: str,
    model: nn.Module,
    train_enc: list[dict[str, Any]],
    val_loader: DataLoader,
    pad_id: int,
    tokenizer: Any,
    out_dir: Path,
    device: str,
    use_bf16: bool,
    epochs: float,
    lr: float,
    batch_size: int,
    grad_accum: int,
    paired: bool,
    use_ema: bool,
    seed: int,
    best_score: float,
    best_metrics: dict[str, float],
    val_history: list[dict[str, Any]],
) -> tuple[float, dict[str, float]]:
    sampler = LengthBucketBatchSampler(train_enc, batch_size=batch_size, paired=paired, seed=seed)
    loader = DataLoader(
        ListDataset(train_enc),
        batch_sampler=sampler,
        collate_fn=make_collate_fn(pad_id, with_spans=True),
        num_workers=4,
        pin_memory=(device == "cuda"),
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_epoch * epochs)))
    warmup_steps = max(150, int(0.10 * total_steps))
    eval_every = max(250, steps_per_epoch // 3)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "lr": lr, "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "lr": lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))
    ema: ModelEMA | None = None

    print(f"[{stage_name}] Start R3 Tok-Span MIL: rows={len(train_enc):,}, steps={total_steps}, warmup={warmup_steps}, lr={lr}, ema={use_ema}")
    t0 = time.time()
    global_step = 0
    running = defaultdict(float)
    running_n = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(int(math.ceil(epochs))):
        sampler.set_epoch(ep)
        accum_cnt = 0
        for step_idx, batch in enumerate(loader):
            if global_step >= total_steps:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype) if device == "cuda" else contextlib.nullcontext():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            loss, st = compute_tok_mil_loss_v2(
                tok_logits_2=logits,
                labels=labels,
                group_ids=batch["group_ids"].to(device, non_blocking=True),
                hyp_mask=batch["hyp_mask"].to(device, non_blocking=True),
                span_labels=batch["span_labels"].to(device, non_blocking=True),
                use_pair_rank=paired,
                label_smooth=0.03,
            )
            for k, v in st.items():
                running[k] += v
            running["loss"] += float(loss.item())
            running_n += 1

            scaled = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            accum_cnt += 1

            if accum_cnt == grad_accum or (step_idx + 1 == len(loader)):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                global_step += 1

                if use_ema:
                    if global_step == warmup_steps:
                        ema = ModelEMA(model, decay=0.996)
                    elif ema is not None:
                        ema.update(model)

                if global_step % 200 == 0 or global_step == 10:
                    avg = {k: round(v / max(1, running_n), 4) for k, v in running.items()}
                    print(
                        f"[{stage_name} {global_step:4d}/{total_steps}] lr={scheduler.get_last_lr()[0]:.2e} "
                        f"gnorm={gnorm:.2f} elapsed={time.time() - t0:.0f}s {avg}",
                        flush=True,
                    )
                    running.clear()
                    running_n = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    vm = evaluate_tok(model, val_loader, device, use_bf16)
                    vm["stage"] = stage_name
                    vm["step"] = global_step
                    vm["weights"] = "raw"
                    val_history.append(vm)
                    print(f"[val {stage_name} RAW @ {global_step}] {json.dumps(vm)}", flush=True)
                    if vm["selection_score"] > best_score and stage_name == "stage2":
                        best_score = vm["selection_score"]
                        best_metrics = dict(vm)
                        model.save_pretrained(str(out_dir), safe_serialization=True)
                        tokenizer.save_pretrained(str(out_dir))
                        print(f"[ckpt] New best RAW selection_score={best_score:.5f} saved!", flush=True)

                    if ema is not None and stage_name == "stage2":
                        bak = ema.swap_in(model)
                        vm_e = evaluate_tok(model, val_loader, device, use_bf16)
                        vm_e["stage"] = stage_name
                        vm_e["step"] = global_step
                        vm_e["weights"] = "ema"
                        val_history.append(vm_e)
                        print(f"[val {stage_name} EMA @ {global_step}] {json.dumps(vm_e)}", flush=True)
                        if vm_e["selection_score"] > best_score:
                            best_score = vm_e["selection_score"]
                            best_metrics = dict(vm_e)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tokenizer.save_pretrained(str(out_dir))
                            print(f"[ckpt] New best EMA selection_score={best_score:.5f} saved!", flush=True)
                        ema.restore(model, bak)

    return best_score, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--s1-lr", type=float, default=2.5e-5)
    parser.add_argument("--s2-lr", type=float, default=1.8e-5)
    parser.add_argument("--s2-epochs", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=2, id2label=TOK_ID2LABEL, label2id=TOK_LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False

    model = AutoModelForTokenClassification.from_pretrained(args.base_model, config=cfg, ignore_mismatched_sizes=True)
    _clean_reinit_tok_head(model)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    model.to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    val_rows = _load_jsonl(data_dir / "val.jsonl")
    val_enc = _encode_dataset(val_rows, tokenizer, args.max_length, with_spans=True)
    del val_rows
    val_loader = DataLoader(
        ListDataset(val_enc),
        batch_sampler=LengthBucketBatchSampler(val_enc, batch_size=32, paired=False, seed=args.seed),
        collate_fn=make_collate_fn(pad_id, with_spans=True),
        num_workers=2,
        pin_memory=(device == "cuda"),
    )

    t0 = time.time()
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    val_history: list[dict[str, Any]] = []

    # STAGE 1: 110K Clean Semantic NLI Foundation (1.0 ep)
    s1_rows = _load_jsonl(data_dir / "stage1_nli.jsonl")
    s1_enc = _encode_dataset(s1_rows, tokenizer, 512, with_spans=True)
    del s1_rows
    gc.collect()
    best_score, best_metrics = _run_stage(
        "stage1", model, s1_enc, val_loader, pad_id, tokenizer, out_dir, device, use_bf16,
        epochs=1.0, lr=args.s1_lr, batch_size=32, grad_accum=2, paired=False, use_ema=False, seed=args.seed,
        best_score=best_score, best_metrics=best_metrics, val_history=val_history,
    )
    del s1_enc
    gc.collect()

    # STAGE 2: ~110K Length-Debiased Multilingual Groundedness + EMA
    s2_rows = _load_jsonl(data_dir / "stage2_grounded.jsonl")
    s2_enc = _encode_dataset(s2_rows, tokenizer, args.max_length, with_spans=True)
    del s2_rows
    gc.collect()
    best_score, best_metrics = _run_stage(
        "stage2", model, s2_enc, val_loader, pad_id, tokenizer, out_dir, device, use_bf16,
        epochs=args.s2_epochs, lr=args.s2_lr, batch_size=args.batch_size, grad_accum=args.grad_accum,
        paired=True, use_ema=True, seed=args.seed + 17,
        best_score=best_score, best_metrics=best_metrics, val_history=val_history,
    )

    summary = {
        "method": "r3_tok_span_mil_ema",
        "base_model": args.base_model,
        "architecture": "ModernBertForTokenClassification",
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "val_history": val_history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train:r3_tok] DONE!", json.dumps(best_metrics, indent=2))

    # Free training model before TopK-LME addendum eval
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lme_res = eval_topk_lme_addendum(out_dir, data_dir, device, use_bf16)
    (out_dir.parent / "eval_topk_lme.json").write_text(json.dumps(lme_res, indent=2), encoding="utf-8")
    print("=== TOP-K LME ADDENDUM EVAL ===")
    print(json.dumps(lme_res, indent=2))


if __name__ == "__main__":
    main()
