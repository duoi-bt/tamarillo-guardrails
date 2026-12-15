"""v2.1 1,024-d Penultimate Feature-KD + Logit-KD Trainer for Tamarillo/ai-text-forensics-guard-tiny-en (32M Ettin).

Hypothesis: v2 distilled only 1 scalar logit margin (z_t = logit_1 - logit_0) with aggressive fp_weight=1.65,
leaving a -12.1pp gap vs. base-en (396M) on RAID Unseen Domains (0.742 vs. 0.863) and -2.8pp on dmitva (0.959 vs. 0.987).
Pre-computing and distilling base-en's full 1,024-d penultimate representation (via a discarded 2-layer GELU MLP
projector) alongside Soft-Logit KD, Z-score Margin MSE, Balanced Low-FPR BCE (fp_weight=1.40), and Paired
Clean-vs-Humanized KL transfers cross-domain forensic geometry without changing the 32M architecture or latency.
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
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from schema import ID2LABEL, LABEL2ID
from train import (
    GroupLengthBatchSampler,
    ListDataset,
    ModelEMA,
    _clean_reinit_seq_head,
    _load_jsonl,
    evaluate,
    fit_temperature,
)


@torch.no_grad()
def precompute_teacher_logits_and_feats(
    teacher_id: str,
    rows: list[dict[str, Any]],
    max_length: int,
    device: str,
) -> tuple[np.ndarray, torch.Tensor, int]:
    """One-pass OOM-safe precomputation of teacher scalar margins [N] and FP16 penultimate features [N, t_dim]."""
    t0 = time.time()
    print(f"[fkd] Loading frozen bf16 teacher: {teacher_id} ...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_id, use_fast=True)
    t_mod = AutoModelForSequenceClassification.from_pretrained(
        teacher_id, attn_implementation="eager", torch_dtype=torch.bfloat16
    )
    if hasattr(t_mod.config, "reference_compile"):
        t_mod.config.reference_compile = False
    t_mod.to(device).eval()

    t_dim = int(t_mod.classifier.in_features)
    t_box: list[torch.Tensor] = []

    def _t_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        t_box.clear()
        t_box.append(inp[0])
        return None

    th = t_mod.classifier.register_forward_pre_hook(_t_hook)
    n = len(rows)
    lens = [len(r["text"]) for r in rows]
    order = sorted(range(n), key=lambda i: lens[i])
    z_out = np.zeros(n, dtype=np.float32)
    f_out = torch.zeros((n, t_dim), dtype=torch.float16)

    i = 0
    while i < n:
        cand_bs = 48
        for test_bs in (48, 24, 12, 6, 3, 1):
            end_idx = min(n - 1, i + test_bs - 1)
            max_ch = lens[order[end_idx]]
            if max_ch <= 600:
                cand_bs = min(test_bs, 48)
                break
            if max_ch <= 1400 and test_bs <= 24:
                cand_bs = test_bs
                break
            if max_ch <= 2800 and test_bs <= 12:
                cand_bs = test_bs
                break
            if max_ch <= 5200 and test_bs <= 6:
                cand_bs = test_bs
                break
            if max_ch <= 8500 and test_bs <= 3:
                cand_bs = test_bs
                break
            if test_bs == 1:
                cand_bs = 1
        idxs = order[i : i + cand_bs]
        try:
            enc = t_tok(
                [rows[k]["text"] for k in idxs],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = t_mod(**enc).logits.float()
            zv = (lg[:, 1] - lg[:, 0]).cpu().numpy()
            fv = t_box[0].to(torch.float16).cpu()
            for j, k in enumerate(idxs):
                z_out[k] = float(zv[j])
                f_out[k] = fv[j]
            del enc, lg, fv
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for k in idxs:
                enc1 = t_tok(
                    [rows[k]["text"]],
                    truncation=True,
                    max_length=max_length,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )
                enc1 = {kk: vv.to(device) for kk, vv in enc1.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg1 = t_mod(**enc1).logits.float()
                z_out[k] = float((lg1[0, 1] - lg1[0, 0]).cpu().item())
                f_out[k] = t_box[0][0].to(torch.float16).cpu()
                del enc1, lg1
        i += len(idxs)
        if (i % 10000) < len(idxs) or i >= n:
            print(f"[fkd] Cached {min(i, n):,}/{n:,} teacher margins + {t_dim}-d feats ({time.time() - t0:.1f}s)", flush=True)

    th.remove()
    del t_mod, t_tok
    gc.collect()
    torch.cuda.empty_cache()
    return z_out, f_out, t_dim


def encode_rows(rows: list[dict[str, Any]], tok: Any, max_len: int, teacher_z: np.ndarray | None = None) -> list[dict[str, Any]]:
    out = []
    gid_map: dict[str, int] = {}
    for i in range(0, len(rows), 512):
        ch = rows[i : i + 512]
        enc = tok([r["text"] for r in ch], truncation=True, max_length=max_len, return_token_type_ids=False)
        for j, (r, ids, am) in enumerate(zip(ch, enc["input_ids"], enc["attention_mask"])):
            gs = str(r.get("group_id") or "")
            if gs:
                if gs not in gid_map:
                    gid_map[gs] = len(gid_map) + 1
                gid = gid_map[gs]
            else:
                gid = 0
            item: dict[str, Any] = {
                "row_id": i + j,
                "input_ids": ids,
                "attention_mask": am,
                "label": int(r["label"]),
                "group_id": gid,
                "length": len(ids),
            }
            if teacher_z is not None:
                item["teacher_z"] = float(teacher_z[i + j])
            out.append(item)
    return out


def make_collate(pad_id: int, teacher_feats: torch.Tensor | None):
    def _fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        am = torch.zeros((bs, ml), dtype=torch.long)
        y = torch.zeros(bs, dtype=torch.long)
        g = torch.zeros(bs, dtype=torch.long)
        tz = torch.zeros(bs, dtype=torch.float32) if teacher_feats is not None else None
        rids = [int(x["row_id"]) for x in batch]
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            am[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            y[i] = x["label"]
            g[i] = x["group_id"]
            if tz is not None:
                tz[i] = x["teacher_z"]
        res = {"input_ids": ids, "attention_mask": am, "labels": y, "group_ids": g}
        if tz is not None and teacher_feats is not None:
            res["teacher_z"] = tz
            res["teacher_f"] = teacher_feats[rids]
        return res

    return _fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=str, default="jhu-clsp/ettin-encoder-32m")
    ap.add_argument("--warm-start", action="store_true", help="Keep pretrained classification head when warm-starting from a Tamarillo checkpoint")
    ap.add_argument("--teacher-id", type=str, default="Tamarillo/ai-text-forensics-guard-base-en")
    ap.add_argument("--teacher2-id", type=str, default="", help="Optional second teacher for 2-teacher ensemble margin KD (Born-Again self-teacher)")
    ap.add_argument("--teacher2-weight", type=float, default=0.0, help="Blend weight for teacher2 scalar margins (0..1)")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=3.5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--fp-weight", type=float, default=1.40)
    ap.add_argument("--lam-kl", type=float, default=0.30)
    ap.add_argument("--sup-weight", type=float, default=0.30)
    ap.add_argument("--kd-weight", type=float, default=0.40)
    ap.add_argument("--feat-weight", type=float, default=0.30)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")

    teacher_z, teacher_feats, t_dim = precompute_teacher_logits_and_feats(
        args.teacher_id, train_rows, args.max_length, device
    )
    if args.teacher2_id and args.teacher2_weight > 0.0:
        w2 = float(args.teacher2_weight)
        print(f"[fkd] Precomputing Teacher #2 ({args.teacher2_id}, weight={w2:.2f}) ...", flush=True)
        teacher2_z, _, _ = precompute_teacher_logits_and_feats(
            args.teacher2_id, train_rows, args.max_length, device
        )
        teacher_z = (1.0 - w2) * teacher_z + w2 * teacher2_z
        del teacher2_z
        gc.collect()

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "classifier_pooling"):
        cfg.classifier_pooling = "mean"

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True
    )
    if not args.warm_start:
        _clean_reinit_seq_head(model)
    else:
        print(f"[fkd] Warm-starting classifier head from {args.base_model}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    s_dim = int(model.classifier.in_features)
    feat_proj = nn.Sequential(nn.Linear(s_dim, t_dim), nn.GELU(), nn.Linear(t_dim, t_dim)).to(device)
    print(f"[fkd] Student {args.base_model} ({sum(p.numel() for p in model.parameters())/1e6:.2f}M): {s_dim}-d -> {t_dim}-d MLP projector", flush=True)

    s_box: list[torch.Tensor] = []

    def _s_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        s_box.clear()
        s_box.append(inp[0])
        return None

    sh = model.classifier.register_forward_pre_hook(_s_hook)

    train_enc = encode_rows(train_rows, tok, args.max_length, teacher_z=teacher_z)
    val_enc = encode_rows(val_rows, tok, args.max_length, teacher_z=None)
    n_train, n_val = len(train_enc), len(val_enc)
    del train_rows, val_rows, teacher_z
    gc.collect()

    tr_sampler = GroupLengthBatchSampler(train_enc, batch_size=args.batch_size, paired=True, seed=args.seed)
    va_sampler = GroupLengthBatchSampler(val_enc, batch_size=24, paired=False, seed=args.seed)
    tr_loader = DataLoader(ListDataset(train_enc), batch_sampler=tr_sampler, collate_fn=make_collate(pad_id, teacher_feats), num_workers=0, pin_memory=True)
    va_loader = DataLoader(ListDataset(val_enc), batch_sampler=va_sampler, collate_fn=make_collate(pad_id, None), num_workers=0, pin_memory=True)

    steps_per_ep = max(1, math.ceil(len(tr_loader) / args.grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = max(120, int(0.08 * total_steps))
    eval_every = max(200, steps_per_ep // 2)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    body_dec, body_nodec, head_p = [], [], list(feat_proj.parameters())
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ("classifier", "head")):
            head_p.append(p)
        elif any(nd in n for nd in no_decay):
            body_nodec.append(p)
        else:
            body_dec.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": body_dec, "lr": args.lr, "weight_decay": 0.01},
            {"params": body_nodec, "lr": args.lr, "weight_decay": 0.0},
            {"params": head_p, "lr": args.lr * 3.5, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    ema: ModelEMA | None = None

    print(
        f"[train_v2.1_fkd] train={n_train:,}, val={n_val:,}, steps={total_steps}, lr={args.lr}, "
        f"fp_w={args.fp_weight}, sup={args.sup_weight}, kd={args.kd_weight}, feat={args.feat_weight}, lam_kl={args.lam_kl}",
        flush=True,
    )
    t0 = time.time()
    global_step = 0
    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_z_y: tuple[np.ndarray, np.ndarray] | None = None
    val_history: list[dict[str, Any]] = []
    running = defaultdict(float)
    running_n = 0
    model.train()
    feat_proj.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(int(math.ceil(args.epochs))):
        tr_sampler.set_epoch(ep)
        accum = 0
        for step_idx, batch in enumerate(tr_loader):
            if global_step >= total_steps:
                break
            ids = batch["input_ids"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            g = batch["group_ids"].to(device, non_blocking=True)
            tz = batch["teacher_z"].to(device, non_blocking=True)
            tf = batch["teacher_f"].to(device, non_blocking=True).float()

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(input_ids=ids, attention_mask=am).logits
            logits32 = logits.float()
            s_feat = s_box[0].float()

            # 1. Balanced Low-FPR BCE
            z = logits32[:, 1] - logits32[:, 0]
            yf = y.float()
            y_sm = yf * 0.975 + 0.0125
            w = torch.where(y == 0, torch.full_like(yf, args.fp_weight), torch.ones_like(yf))
            l_bce = (F.binary_cross_entropy_with_logits(z, y_sm, reduction="none") * w).mean()

            # 2. Paired Clean-vs-Humanized KL consistency
            same_g = (g.unsqueeze(1) == g.unsqueeze(0)) & (g.unsqueeze(1) > 0)
            upper = torch.triu(same_g, diagonal=1)
            n_pairs = int(upper.sum().item())
            if n_pairs > 0:
                log_p = F.log_softmax(logits32, dim=-1)
                p = log_p.exp()
                i_idx, j_idx = upper.nonzero(as_tuple=True)
                l_kl = 0.5 * (
                    F.kl_div(log_p[i_idx], p[j_idx].detach(), reduction="batchmean")
                    + F.kl_div(log_p[j_idx], p[i_idx].detach(), reduction="batchmean")
                )
            else:
                l_kl = torch.zeros((), device=device)

            # 3. Soft-Logit KD + Z-Score Margin MSE
            T = args.kd_temp
            p_t = torch.sigmoid(tz / T)
            l_soft = (F.binary_cross_entropy_with_logits(z / T, p_t, reduction="none") * w).mean() * (T * T)
            z_std = (z - z.mean()) / (z.std(unbiased=False) + 1e-5)
            t_std = (tz - tz.mean()) / (tz.std(unbiased=False) + 1e-5)
            l_kd = 0.70 * l_soft + 0.30 * F.mse_loss(z_std, t_std)

            # 4. 1,024-d Penultimate Feature-KD (cosine + normalized MSE)
            sp = F.normalize(feat_proj(s_feat), dim=-1)
            tn = F.normalize(tf, dim=-1)
            l_feat = (1.0 - (sp * tn).sum(dim=-1)).mean() + 0.5 * F.mse_loss(sp, tn)

            loss = args.sup_weight * l_bce + args.kd_weight * l_kd + args.feat_weight * l_feat + args.lam_kl * l_kl
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                continue

            running["loss"] += float(loss.item())
            running["bce"] += float(l_bce.item())
            running["kd"] += float(l_kd.item())
            running["feat"] += float(l_feat.item())
            running_n += 1

            (loss / args.grad_accum).backward()
            accum += 1
            if accum == args.grad_accum or (step_idx + 1 == len(tr_loader)):
                all_p = list(model.parameters()) + list(feat_proj.parameters())
                gnorm = float(torch.nn.utils.clip_grad_norm_(all_p, 1.0).item())
                if math.isfinite(gnorm):
                    optimizer.step()
                    scheduler.step()
                    if global_step == warmup_steps:
                        ema = ModelEMA(model, decay=0.996)
                    elif ema is not None:
                        ema.update(model)
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

                if global_step % 150 == 0 or global_step == 10:
                    avg = {k: round(v / max(1, running_n), 4) for k, v in running.items()}
                    print(f"[{global_step:4d}/{total_steps}] lr={scheduler.get_last_lr()[0]:.2e} gnorm={gnorm:.2f} elapsed={time.time()-t0:.0f}s {avg}", flush=True)
                    running.clear()
                    running_n = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    for tag, swap in (("raw", False), ("ema", True)):
                        if swap and ema is None:
                            continue
                        bak = ema.swap_in(model) if swap else None
                        vm, z_v, y_v = evaluate(model, va_loader, device, use_bf16)
                        sel = round(0.35 * vm["roc_auc"] + 0.35 * vm["tpr_at_5fpr"] + 0.15 * vm["macro_f1"] + 0.15 * (1.0 - vm["fpr_at_050"]), 5)
                        vm["selection_score_v2"] = sel
                        vm["step"] = global_step
                        vm["weights"] = tag
                        val_history.append(vm)
                        print(f"[val {tag.upper()} @ {global_step}] {json.dumps(vm)}", flush=True)
                        if sel > best_score:
                            best_score = sel
                            best_metrics = dict(vm)
                            best_z_y = (z_v, y_v)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                            print(f"[ckpt] New best {tag.upper()} selection_score_v2={best_score:.5f} saved!", flush=True)
                        if bak is not None:
                            ema.restore(model, bak)
                    model.train()
                    feat_proj.train()

    sh.remove()
    cal = fit_temperature(best_z_y[0], best_z_y[1]) if best_z_y is not None else {}
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "version": "v2.1",
        "method": "forensics_v2.1_1024d_feature_kd_logit_kd_humanizer_kl",
        "base_model": args.base_model,
        "teacher_id": args.teacher_id,
        "fp_weight": args.fp_weight,
        "sup_weight": args.sup_weight,
        "kd_weight": args.kd_weight,
        "feat_weight": args.feat_weight,
        "train_examples": n_train,
        "val_examples": n_val,
        "max_length": args.max_length,
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_metrics,
        "calibration": cal,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train_v2.1_fkd] DONE!", json.dumps({"best_val": best_metrics, "calibration": cal}, indent=2), flush=True)


if __name__ == "__main__":
    main()
