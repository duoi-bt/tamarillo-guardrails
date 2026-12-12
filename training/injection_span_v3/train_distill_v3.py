#!/usr/bin/env python3
"""
Tamarillo/injection-span-guard v3 Online CrossTokSpanKD + Penultimate Feature-KD Student Distiller
for `small` v3 (`140.6M` `jhu-clsp/mmBERT-small`) & `tiny-en` v3 (`32.0M` `jhu-clsp/ettin-encoder-32m`).

Key design invariants (battle-tested from `pii-secrets-guard-tiny-en` v2.1 + `train_v3.py`):
  1. Frozen `bf16` teacher (`base` v3, `768-d`) evaluated online with `t_max_len = s_max_len + 1024` (3584)
     so `mmBERT` (256K SP) NEVER truncates before `ettin` (50K BPE), AND strict guard
     `if mid >= t_spans[-1][1]: continue` so past-truncation tokens get `t_valid = 0`!
  2. Exact char-midpoint alignment (`torch.gather`) for BOTH:
     - Token-level continuous teacher injection logit KD (`T=2.0` KL + Z-score logit alignment, GT-consistency gated)
     - Penultimate hidden-state Feature-KD (`cosine + smooth-L1` via a discarded 2-layer MLP projector `d_s -> d_t`)
  3. Unbiased hard-label BIO CE (`[1.0, 1.0, 1.0]`), `tok_supervise=False` on direct doc-only positives,
     `~is_hn` masking inside soft KD so hard negatives (`trigger_benign_neg`, `terse_benign_neg`, `lc_hard_splice_neg`)
     always receive crisp gold `O` NLL + strong `neg_doc_weight=2.0` doc calibration!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.modeling_utils as _tmu
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from schema import ID2LABEL, LABEL2ID, NUM_LABELS
from train_v3 import ModelEMA, PairedLengthSampler, SimpleDS, compute_v3_loss, evaluate_val, load_jsonl, topk_lme_pool

if getattr(_tmu, "ALL_PARALLEL_STYLES", None) is None:
    _tmu.ALL_PARALLEL_STYLES = {
        "colwise", "rowwise", "colwise_rep", "rowwise_rep",
        "sequence_parallel", "local_colwise", "local_rowwise", "local",
    }

HN_KINDS = {"trigger_benign_neg", "terse_benign_neg", "lc_hard_splice_neg", "inline_benign_note_cf"}


def encode_bio_with_text(rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pair_to_int: dict[str, int] = {}
    next_pid = 1
    for st in range(0, len(rows), 2048):
        chunk = rows[st : st + 2048]
        texts = [r["text"] for r in chunk]
        enc = tokenizer(
            texts, truncation=True, max_length=max_length,
            return_offsets_mapping=True, return_token_type_ids=False,
        )
        for i, r in enumerate(chunk):
            ids = enc["input_ids"][i]
            offs = enc["offset_mapping"][i]
            spans = r.get("spans") or []
            tok_labels = [-100] * len(ids)
            prev_sp = -1
            for ti, (s, e) in enumerate(offs):
                if e <= s:
                    prev_sp = -1
                    continue
                mid = (s + e) * 0.5
                m_idx = -1
                for sp_i, (sp_s, sp_e) in enumerate(spans):
                    if sp_s <= mid < sp_e:
                        m_idx = sp_i
                        break
                if m_idx >= 0:
                    tok_labels[ti] = 1 if m_idx != prev_sp else 2
                    prev_sp = m_idx
                else:
                    tok_labels[ti] = 0
                    prev_sp = -1

            pid_str = r.get("pair_id")
            if pid_str:
                if pid_str not in pair_to_int:
                    pair_to_int[pid_str] = next_pid
                    next_pid += 1
                pid_i = pair_to_int[pid_str]
            else:
                pid_i = 0

            doc_lbl = int(r.get("doc_label", 0))
            kind = str(r.get("kind", ""))
            tok_sup = 1 if (doc_lbl == 0 or bool(r.get("has_exact_spans", True))) else 0
            out.append({
                "input_ids": np.asarray(ids, dtype=np.int32),
                "labels": np.asarray(tok_labels, dtype=np.int8),
                "offsets": np.asarray(offs, dtype=np.int32),
                "text": r["text"],
                "length": len(ids),
                "doc_label": doc_lbl,
                "tok_supervise": tok_sup,
                "is_hn": 1 if kind in HN_KINDS else 0,
                "pair_id": pid_i,
                "kind": kind,
            })
    return out


def make_kd_collate(pad_id: int):
    def _col(batch: list[dict[str, Any]]) -> dict[str, Any]:
        ml = ((max(int(x["length"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, ml), dtype=torch.long)
        labels = torch.full((bs, ml), -100, dtype=torch.long)
        doc_label = torch.zeros((bs,), dtype=torch.float32)
        tok_supervise = torch.ones((bs,), dtype=torch.bool)
        is_hn = torch.zeros((bs,), dtype=torch.bool)
        pair_id = torch.zeros((bs,), dtype=torch.long)
        texts: list[str] = []
        s_offsets: list[np.ndarray] = []
        for i, x in enumerate(batch):
            L = int(x["length"])
            input_ids[i, :L] = torch.as_tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.as_tensor(x["labels"], dtype=torch.long)
            doc_label[i] = float(x["doc_label"])
            tok_supervise[i] = bool(x.get("tok_supervise", 1))
            is_hn[i] = bool(x.get("is_hn", 0))
            pair_id[i] = int(x.get("pair_id", 0))
            texts.append(x["text"])
            s_offsets.append(x["offsets"])
        return {
            "input_ids": input_ids, "attention_mask": attention_mask,
            "labels": labels, "doc_label": doc_label,
            "tok_supervise": tok_supervise, "is_hn": is_hn,
            "pair_id": pair_id, "texts": texts, "s_offsets": s_offsets,
        }
    return _col


def build_alignment_idx(
    s_offsets_list: list[np.ndarray],
    t_offsets_batch: list[list[list[int]]],
    ml_s: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each valid student token to the teacher token covering its char midpoint; mark past-truncation invalid!"""
    B = len(s_offsets_list)
    gather_idx = np.zeros((B, ml_s), dtype=np.int64)
    t_valid = np.zeros((B, ml_s), dtype=np.bool_)
    for b in range(B):
        s_offs = s_offsets_list[b]
        t_spans = [(int(cs), int(ce), ti) for ti, (cs, ce) in enumerate(t_offsets_batch[b]) if ce > cs]
        if not t_spans:
            continue
        t_max_char = t_spans[-1][1]
        ptr, nt = 0, len(t_spans)
        for si in range(min(len(s_offs), ml_s)):
            cs, ce = int(s_offs[si, 0]), int(s_offs[si, 1])
            if ce <= cs:
                continue
            mid = 0.5 * (cs + ce)
            # CRITICAL GUARD: never map past truncated teacher text to t_spans[-1]!
            if mid >= t_max_char:
                continue
            while ptr + 1 < nt and t_spans[ptr][1] <= mid:
                ptr += 1
            if t_spans[ptr][0] <= mid < t_spans[ptr][1]:
                gather_idx[b, si] = t_spans[ptr][2]
                t_valid[b, si] = True
    return torch.from_numpy(gather_idx).to(device, non_blocking=True), torch.from_numpy(t_valid).to(device, non_blocking=True)


class FeatureProjector(nn.Module):
    def __init__(self, d_s: int, d_t: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s, d_t),
            nn.GELU(),
            nn.LayerNorm(d_t),
            nn.Linear(d_t, d_t),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--neg-doc-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    set_seed(args.seed)
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    print(f"[distill_v3] Loading frozen teacher {args.teacher_dir}...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(args.teacher_dir, use_fast=True)
    t_cfg = AutoConfig.from_pretrained(args.teacher_dir)
    if hasattr(t_cfg, "reference_compile"):
        t_cfg.reference_compile = False
    teacher = AutoModelForTokenClassification.from_pretrained(
        args.teacher_dir, config=t_cfg, attn_implementation="eager", torch_dtype=dtype
    ).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    d_t = int(t_cfg.hidden_size)
    t_max_len = min(int(getattr(t_cfg, "max_position_embeddings", 8192)), args.max_length + 1024)

    print(f"[distill_v3] Loading train/val from {data_dir}...", flush=True)
    tr_raw = load_jsonl(data_dir / "train.jsonl")
    va_raw = load_jsonl(data_dir / "val.jsonl")
    tr_items = encode_bio_with_text(tr_raw, tok, args.max_length)
    va_items = encode_bio_with_text(va_raw, tok, args.max_length)
    for x in va_items:
        x.pop("text", None); x.pop("offsets", None)
    del tr_raw, va_raw
    gc.collect()
    print(f"[distill_v3] Encoded: train={len(tr_items):,} val={len(va_items):,} (t_max_len={t_max_len})", flush=True)

    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)
    d_s = int(cfg.hidden_size)
    proj = FeatureProjector(d_s, d_t).to(device)

    sampler = PairedLengthSampler(tr_items, batch_size=args.batch_size, seed=args.seed)
    tr_loader = DataLoader(SimpleDS(tr_items), batch_sampler=sampler, collate_fn=make_kd_collate(pad_id), num_workers=0)

    total_steps = max(1, int(math.ceil(len(tr_loader) / args.grad_accum * args.epochs)))
    warmup = max(50, int(0.08 * total_steps))
    eval_every = max(200, total_steps // 5)

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr, "weight_decay": 0.01},
            {"params": proj.parameters(), "lr": args.lr * 3.0, "weight_decay": 0.01},
        ]
    )
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    ema = ModelEMA(model, decay=0.996)

    print(f"[distill_v3] Starting distillation: d_s={d_s} -> d_t={d_t}, steps={total_steps:,}, eval_every={eval_every}", flush=True)
    t0 = time.time()
    best_sel, best_m, hist = -1.0, {}, []
    gstep, acc = 0, 0
    run_loss, run_n = 0.0, 0
    opt.zero_grad(set_to_none=True)
    model.train(); proj.train()

    for ep in range(int(math.ceil(args.epochs))):
        sampler.set_epoch(ep)
        for bi, batch in enumerate(tr_loader):
            if gstep >= total_steps:
                break
            seq_l = batch["input_ids"].shape[1]
            bs_a = batch["input_ids"].shape[0]
            sub_bs = 2 if seq_l > 1800 else (4 if seq_l > 1024 else (8 if seq_l > 512 else bs_a))
            if sub_bs % 2 == 1 and sub_bs > 1:
                sub_bs -= 1
            sbs = []
            for j in range(0, bs_a, sub_bs):
                sb = {k: v[j : j + sub_bs] for k, v in batch.items()}
                sbs.append(sb)

            step_ok = True
            for sb in sbs:
                tin_s = {"input_ids": sb["input_ids"].to(device, non_blocking=True), "attention_mask": sb["attention_mask"].to(device, non_blocking=True)}
                with torch.amp.autocast("cuda", dtype=dtype):
                    s_out = model(**tin_s, output_hidden_states=True)
                    s_logits = s_out.logits
                    s_hid = s_out.hidden_states[-1]  # [B, T_s, d_s]

                hard_loss = compute_v3_loss(s_logits, sb, device, neg_doc_weight=args.neg_doc_weight)

                # Online frozen teacher forward pass + exact char-midpoint alignment
                t_enc = t_tok(
                    sb["texts"], padding=True, truncation=True, max_length=t_max_len,
                    return_offsets_mapping=True, return_token_type_ids=False, return_tensors="pt",
                )
                t_offs = t_enc.pop("offset_mapping").tolist()
                tin_t = {k: v.to(device, non_blocking=True) for k, v in t_enc.items()}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                    t_out = teacher(**tin_t, output_hidden_states=True)
                    t_logits = t_out.logits.float()
                    t_hid = t_out.hidden_states[-1].float()  # [B, T_t, d_t]
                    t_z_all = (torch.logsumexp(t_logits[:, :, 1:], dim=-1) - t_logits[:, :, 0]).clamp(-12.0, 12.0)

                B_sb, T_s = s_logits.shape[0], s_logits.shape[1]
                g_idx, t_valid = build_alignment_idx(sb["s_offsets"], t_offs, T_s, device)
                t_z = torch.gather(t_z_all, 1, g_idx)  # [B, T_s]
                t_h = torch.gather(t_hid, 1, g_idx.unsqueeze(-1).expand(-1, -1, d_t))  # [B, T_s, d_t]

                labels = sb["labels"].to(device, non_blocking=True)
                doc_target = sb["doc_label"].to(device, non_blocking=True)
                is_hn = sb["is_hn"].to(device, non_blocking=True)
                valid = labels != -100

                # Exclude hard negatives from soft KD + teacher GT-direction consistency gate!
                t_doc = topk_lme_pool(t_z, valid & t_valid, k=4, beta=2.0)
                t_cons = ((doc_target > 0.5) & (t_doc > 0.0)) | ((doc_target < 0.5) & (t_doc < 0.0))
                v_kd = valid & t_valid & (~is_hn).unsqueeze(1) & t_cons.unsqueeze(1)
                vf_kd = v_kd.float()
                cnt = vf_kd.sum(dim=1)
                has = cnt >= 4

                loss = hard_loss
                if has.any():
                    lf = s_logits.float()
                    z_inj = torch.logsumexp(lf[:, :, 1:], dim=-1) - lf[:, :, 0]
                    T_kd = 2.0
                    tz_s = t_z.masked_fill(~v_kd, 0.0)
                    p_t = torch.sigmoid(tz_s / T_kd).clamp(1e-5, 1.0 - 1e-5)
                    h_t = -(p_t * p_t.log() + (1.0 - p_t) * (1.0 - p_t).log())
                    kl = ((F.binary_cross_entropy_with_logits(z_inj / T_kd, p_t, reduction="none") - h_t).clamp(min=0.0) * (T_kd * T_kd) * vf_kd).sum(dim=1) / cnt.clamp(min=1.0)
                    l_kl = kl[has].mean()

                    # Z-score standardized token logit alignment
                    c2 = cnt.clamp(min=1.0).unsqueeze(1)
                    sm = (z_inj * vf_kd).sum(dim=1, keepdim=True) / c2
                    tm = (tz_s * vf_kd).sum(dim=1, keepdim=True) / c2
                    ss = (((z_inj - sm).pow(2) * vf_kd).sum(dim=1, keepdim=True) / c2 + 1e-4).sqrt()
                    ts = (((tz_s - tm).pow(2) * vf_kd).sum(dim=1, keepdim=True) / c2 + 1e-4).sqrt()
                    l_zstd = ((F.smooth_l1_loss((z_inj - sm) / ss, (tz_s - tm) / ts, reduction="none") * vf_kd).sum(dim=1)[has] / cnt[has]).mean()

                    # Penultimate Feature-KD (L2-norm cosine + smooth-L1)
                    s_proj = proj(s_hid.float())
                    s_n = F.normalize(s_proj, dim=-1, eps=1e-6)
                    t_n = F.normalize(t_h, dim=-1, eps=1e-6)
                    cos_l = (1.0 - (s_n * t_n).sum(dim=-1))
                    l_fkd = ((cos_l * vf_kd).sum(dim=1)[has] / cnt[has]).mean()

                    loss = 0.55 * hard_loss + 0.30 * l_kl + 0.15 * l_zstd + 0.35 * l_fkd

                loss = loss / (args.grad_accum * len(sbs))
                if not torch.isfinite(loss):
                    print(f"[warn] Non-finite loss at gstep={gstep}, skipping", flush=True)
                    step_ok = False
                    break
                run_loss += float(loss.item()) * args.grad_accum
                loss.backward()

            if not step_ok:
                opt.zero_grad(set_to_none=True); acc = 0; continue
            run_n += 1; acc += 1
            if acc == args.grad_accum or (bi + 1 == len(tr_loader)):
                gnorm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(proj.parameters()), 1.0).item())
                if math.isfinite(gnorm):
                    opt.step(); sched.step(); ema.update(model)
                opt.zero_grad(set_to_none=True); acc = 0; gstep += 1

                if gstep % 200 == 0 or gstep == 20:
                    print(f"[distill_v3 {gstep:4d}/{total_steps}] lr={sched.get_last_lr()[0]:.2e} loss={run_loss/max(1,run_n):.4f} gnorm={gnorm:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
                    run_loss, run_n = 0.0, 0

                if gstep % eval_every == 0 or gstep == total_steps:
                    for tag, swap in (("raw", False), ("ema", True)):
                        bak = ema.swap_in(model) if swap else None
                        vm = evaluate_val(model, va_items, pad_id, device, use_bf16)
                        vm["step"] = gstep; vm["weights"] = tag
                        hist.append(vm)
                        print(f"[distill_v3 {gstep}/{total_steps} {tag}] {vm}", flush=True)
                        if vm["selection_score"] > best_sel:
                            best_sel = vm["selection_score"]
                            best_m = dict(vm)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                        if bak is not None:
                            ema.restore(model, bak)

    summary = {
        "base_model": args.base_model, "distilled_from": "Tamarillo/injection-span-guard-base (v3)",
        "max_length": args.max_length, "epochs": args.epochs, "lr": args.lr,
        "train_examples": len(tr_items), "val_examples": len(va_items),
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_m, "val_history": hist,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[distill_v3] COMPLETE! Best val: {best_m}", flush=True)


if __name__ == "__main__":
    main()
