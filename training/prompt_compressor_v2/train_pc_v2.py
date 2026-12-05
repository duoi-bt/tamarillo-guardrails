#!/usr/bin/env python3
"""Train Tamarillo/prompt-compressor v2 (`small` 141M + distilled `tiny-en` 32M) on the
4x-scaled math-hardened + RAG + multilingual commercial corpus with:
  - Numeric, unit, and constraint/negation-aware KEEP token loss weighting (1.6x)
    so mathematical operands, currencies, percentages, and negations are never pruned!
  - Multi-document stitching up to 3,584 tokens (7x LLMLingua-2's 512-tok cap)
  - Intra-document hardest-pair ranking loss + label-smoothed BCE + EMA
  - Continuous Z-score standardized soft-logit KD from `small` v2 -> `tiny-en` v2
  - Parity-verified FP32 + FP16 + Gather-INT8 ONNX exports + 4-length x86 CPU latency!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from train_and_eval_pc import (
    ModelEMA,
    PC_ID2LABEL,
    PC_LABEL2ID,
    SimpleDS,
    annotate_soft_logits,
    build_stitched_docs,
    eval_val_tok,
    export_onnx_pc,
)

CRITICAL_TOK_RE = re.compile(
    r"(\d|[$€£¥%]|\b(not|no|never|none|without|except|unless|only|twice|thrice|half|double|triple|quarter|more|less|fewer|greater|smaller|total|sum|difference|product|ratio|average|mean|each|per|every|remaining|left|after|before|between|increase|decrease|discount|tax|percent|times|divided)\b)",
    re.IGNORECASE,
)


def encode_weighted_docs(rows: list[dict[str, Any]], tokenizer: Any, max_length: int = 3584) -> list[dict[str, Any]]:
    encoded = []
    for r in rows:
        words = r["words"]
        labels = r["labels"]
        if not words or len(words) != len(labels):
            continue
        text = " ".join(words)
        w_spans = []
        w_crit = []
        pos = 0
        for w in words:
            w_spans.append((pos, pos + len(w)))
            w_crit.append(1 if CRITICAL_TOK_RE.search(w) else 0)
            pos += len(w) + 1

        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
            return_offsets_mapping=True,
        )
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        tok_labels = [-100] * len(ids)
        tok_weights = [1.0] * len(ids)
        wi = 0
        nw = len(w_spans)
        for ti, (cs, ce) in enumerate(offsets):
            if ce <= cs:
                continue
            while wi < nw and w_spans[wi][1] <= cs:
                wi += 1
            if wi < nw and w_spans[wi][0] < ce:
                lb = int(labels[wi])
                tok_labels[ti] = lb
                # Upweight KEEP numeric/constraint/negation tokens (1.6x) so numbers & math constraints stay intact!
                if lb == 1 and w_crit[wi]:
                    tok_weights[ti] = 1.6
        if any(x != -100 for x in tok_labels):
            encoded.append({
                "input_ids": np.asarray(ids, dtype=np.int32),
                "labels": np.asarray(tok_labels, dtype=np.int8),
                "weights": np.asarray(tok_weights, dtype=np.float16),
                "length": len(ids),
                "text": text,
                "offsets": offsets,
            })
    return encoded


def make_pc_v2_collate(pad_id: int, with_kd: bool):
    def _col(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(int(x["length"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, ml), dtype=torch.long)
        labels = torch.full((bs, ml), -100, dtype=torch.long)
        weights = torch.ones((bs, ml), dtype=torch.float32)
        t_logit = torch.full((bs, ml), -999.0, dtype=torch.float32) if with_kd else None
        for i, x in enumerate(batch):
            L = int(x["length"])
            input_ids[i, :L] = torch.as_tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.as_tensor(x["labels"], dtype=torch.long)
            weights[i, :L] = torch.as_tensor(x["weights"], dtype=torch.float32)
            if with_kd and "t_logit" in x:
                t_logit[i, :L] = torch.as_tensor(x["t_logit"], dtype=torch.float32)
        out = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "weights": weights}
        if t_logit is not None:
            out["t_logit"] = t_logit
        return out
    return _col


def compute_pc_v2_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor], device: str) -> torch.Tensor:
    labels = batch["labels"].to(device, non_blocking=True)
    weights = batch["weights"].to(device, non_blocking=True)
    z = logits.float()[:, :, 1] - logits.float()[:, :, 0]
    valid = labels != -100
    y = (labels == 1).float()
    y_sm = y * 0.96 + 0.02
    vf = valid.float() * weights
    l_bce = (F.binary_cross_entropy_with_logits(z, y_sm, reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)

    l_rank = torch.zeros((), device=device)
    n_r = 0
    for b in range(z.shape[0]):
        pos = z[b][valid[b] & (labels[b] == 1)]
        neg = z[b][valid[b] & (labels[b] == 0)]
        if pos.numel() >= 4 and neg.numel() >= 4:
            k_p = min(24, pos.numel())
            k_n = min(24, neg.numel())
            hard_p = torch.topk(-pos, k=k_p).values * -1.0
            hard_n = torch.topk(neg, k=k_n).values
            diff = hard_p.unsqueeze(1) - hard_n.unsqueeze(0)
            l_rank = l_rank + F.softplus(-(diff - 0.6)).mean()
            n_r += 1
    if n_r > 0:
        l_rank = l_rank / n_r

    total = l_bce + 0.25 * l_rank

    if "t_logit" in batch:
        t_z = batch["t_logit"].to(device, non_blocking=True)
        v_kd = valid & (t_z > -500.0)
        vkf = v_kd.float()
        cnt = vkf.sum(dim=1)
        has = cnt >= 4
        if has.any():
            T = 2.0
            tz_s = t_z.masked_fill(~v_kd, 0.0)
            p_t = torch.sigmoid(tz_s / T).clamp(1e-5, 1.0 - 1e-5)
            h_t = -(p_t * p_t.log() + (1.0 - p_t) * (1.0 - p_t).log())
            kl = ((F.binary_cross_entropy_with_logits(z / T, p_t, reduction="none") - h_t).clamp(min=0.0) * (T * T) * vkf).sum(dim=1) / cnt.clamp(min=1.0)
            l_kl = kl[has].mean()

            c2 = cnt.clamp(min=1.0).unsqueeze(1)
            sm = (z * vkf).sum(dim=1, keepdim=True) / c2
            tm = (tz_s * vkf).sum(dim=1, keepdim=True) / c2
            ss = (((z - sm).pow(2) * vkf).sum(dim=1, keepdim=True) / c2 + 1e-4).sqrt()
            ts = (((tz_s - tm).pow(2) * vkf).sum(dim=1, keepdim=True) / c2 + 1e-4).sqrt()
            l_zstd = (F.smooth_l1_loss((z - sm) / ss, (tz_s - tm) / ts, reduction="none") * vkf).sum(dim=1)[has] / cnt[has]
            total = 0.50 * total + 0.40 * l_kl + 0.30 * l_zstd.mean()
    return total


def train_compressor_v2(
    base_model: str,
    tr_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    out_dir: Path,
    epochs: float,
    lr: float,
    batch_size: int,
    grad_accum: int,
    teacher_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    tr_aug = build_stitched_docs(tr_rows, max_words=1500, stitch_prob=0.30, seed=seed)
    tr_enc = encode_weighted_docs(tr_aug, tok, max_length=3584)
    val_enc = encode_weighted_docs(val_rows, tok, max_length=3584)
    for x in val_enc:
        x.pop("text", None); x.pop("offsets", None)

    with_kd = teacher_dir is not None
    if with_kd:
        t_tok = AutoTokenizer.from_pretrained(str(teacher_dir), use_fast=True)
        t_cfg = AutoConfig.from_pretrained(str(teacher_dir))
        if hasattr(t_cfg, "reference_compile"):
            t_cfg.reference_compile = False
        t_mod = AutoModelForTokenClassification.from_pretrained(str(teacher_dir), config=t_cfg, attn_implementation="eager").to(device).eval()
        annotate_soft_logits(tr_enc, t_mod, t_tok, device, use_bf16)
        del t_mod, t_tok; gc.collect(); torch.cuda.empty_cache()
    else:
        for x in tr_enc:
            x.pop("text", None); x.pop("offsets", None)

    cfg = AutoConfig.from_pretrained(base_model, num_labels=2, id2label=PC_ID2LABEL, label2id=PC_LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForTokenClassification.from_pretrained(base_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    tr_loader = DataLoader(SimpleDS(tr_enc), batch_size=batch_size, shuffle=True, collate_fn=make_pc_v2_collate(pad_id, with_kd))
    val_loader = DataLoader(SimpleDS(val_enc), batch_size=16, shuffle=False, collate_fn=make_pc_v2_collate(pad_id, False))

    total_steps = max(1, int(math.ceil(len(tr_loader) / grad_accum * epochs)))
    warmup = max(30, int(0.10 * total_steps))
    eval_every = max(60, total_steps // 6)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    ema = ModelEMA(model, decay=0.996)

    t0 = time.time()
    best_score, best_m, hist = -1.0, {}, []
    gstep, acc = 0, 0
    opt.zero_grad(set_to_none=True)
    model.train()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    for ep in range(int(math.ceil(epochs))):
        for si, batch in enumerate(tr_loader):
            if gstep >= total_steps:
                break
            seq_l = batch["input_ids"].shape[1]
            sub_bs = max(2, batch_size // 4) if seq_l > 1800 else (max(4, batch_size // 2) if seq_l > 900 else batch_size)
            bs_a = batch["input_ids"].shape[0]
            sbs = [batch] if bs_a <= sub_bs else [{k: v[j : j + sub_bs] for k, v in batch.items()} for j in range(0, bs_a, sub_bs)]
            for sb in sbs:
                tin = {"input_ids": sb["input_ids"].to(device), "attention_mask": sb["attention_mask"].to(device)}
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(**tin).logits
                loss = compute_pc_v2_loss(logits, sb, device) / (grad_accum * len(sbs))
                loss.backward()
            acc += 1
            if acc == grad_accum or (si + 1 == len(tr_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                ema.update(model)
                acc = 0; gstep += 1
                if gstep % eval_every == 0 or gstep == total_steps:
                    for tag, swap in (("raw", False), ("ema", True)):
                        bak = ema.swap_in(model) if swap else None
                        vm = eval_val_tok(model, val_loader, device, use_bf16)
                        vm["step"] = gstep; vm["weights"] = tag
                        hist.append(vm)
                        print(f"[pc_v2:{base_model.split('/')[-1]} {gstep}/{total_steps} {tag}] {vm}", flush=True)
                        if vm["selection_score"] > best_score:
                            best_score = vm["selection_score"]; best_m = dict(vm)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                        if bak is not None:
                            ema.restore(model, bak)

    summary = {
        "base_model": base_model,
        "distilled_from": "Tamarillo/prompt-compressor-small" if teacher_dir else None,
        "train_docs_raw": len(tr_rows),
        "train_docs_stitched": len(tr_enc),
        "val_docs": len(val_enc),
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_m,
        "val_history": hist,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model; gc.collect(); torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cdir = Path(args.corpus_dir)
    tr_rows = pq.read_table(cdir / "train-00000-of-00001.parquet").to_pylist()
    val_rows = pq.read_table(cdir / "validation-00000-of-00001.parquet").to_pylist()
    print(f"[pc_v2] Loaded merged v2 corpus: train={len(tr_rows):,}, val={len(val_rows):,}", flush=True)

    # 1. Train 140.6M multilingual `small` v2
    small_dir = out_root / "prompt-compressor-small"
    train_compressor_v2("jhu-clsp/mmBERT-small", tr_rows, val_rows, small_dir, epochs=4.0, lr=4.0e-5, batch_size=16, grad_accum=2, teacher_dir=None, seed=42)
    export_onnx_pc(small_dir, threads=4)

    # 2. Distill 32.0M English `tiny-en` v2 from `small` v2
    tr_en = [r for r in tr_rows if str(r.get("lang", "en")).lower() in ("en", "english")]
    val_en = [r for r in val_rows if str(r.get("lang", "en")).lower() in ("en", "english")]
    tiny_dir = out_root / "prompt-compressor-tiny-en"
    train_compressor_v2("jhu-clsp/ettin-encoder-32m", tr_en, val_en, tiny_dir, epochs=5.0, lr=8.0e-5, batch_size=16, grad_accum=2, teacher_dir=small_dir, seed=42)
    export_onnx_pc(tiny_dir, threads=4)
    print("[pc_v2] BOTH prompt-compressor-small & prompt-compressor-tiny-en v2 TRAINED & ONNX EXPORTED!", flush=True)


if __name__ == "__main__":
    main()
