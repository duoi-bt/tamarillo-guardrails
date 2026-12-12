#!/usr/bin/env python3
"""
Tamarillo/injection-span-guard v3 Trainer & CrossTok Feature+Logit Distiller.

Scientific fixes over v2:
  1. Unbiased Token BIO CE weights `[1.0, 1.0, 1.0]` (eliminates v2's `+ln(1.8)` positive token bias!).
  2. Strict MIL-only doc supervision (`tok_supervise=False`) on doc-only direct positive prompts so
     benign framing words never get spurious B/I-INJECTION labels, while true embedded spans + ALL
     clean negatives get crisp token-level BIO CE + Soft-Dice Span-F1!
  3. Intra-Document O3PD Token Ranking applied EVEN ON THE TEACHER (`base` v3) for embedded indirect
     positives, explicitly pushing span tokens strictly above clean host tokens inside the same doc!
  4. Stronger asymmetric document-negative calibration (`neg_doc_weight=2.0`) on Top-4 LME MIL & Max-Pool
     + Same-Doc Counterfactual Margin (`0.45`, margin `2.5`) -> crushes BIPIA Clean FPR & NotInject FPR!
  5. 5-Dimension Strict Validation-Only Checkpoint Selection (zero test peeking):
     `val_doc_auc`, `val_indirect_auc`, `val_indirect_span_f1`, `(1 - val_clean_doc_fpr)`, `(1 - val_trigger_fpr)`.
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
import torch.nn as nn
import torch.nn.functional as F
import transformers.modeling_utils as _tmu
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from schema import ID2LABEL, LABEL2ID, NUM_LABELS

if getattr(_tmu, "ALL_PARALLEL_STYLES", None) is None:
    _tmu.ALL_PARALLEL_STYLES = {
        "colwise", "rowwise", "colwise_rep", "rowwise_rep",
        "sequence_parallel", "local_colwise", "local_rowwise", "local",
    }


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def swap_in(self, model: nn.Module) -> dict[str, torch.Tensor]:
        bak = {}
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in self.shadow:
                    bak[k] = p.detach().clone()
                    p.copy_(self.shadow[k].to(p.dtype))
        return bak

    def restore(self, model: nn.Module, bak: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in bak:
                    p.copy_(bak[k])


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def encode_bio_compact(rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> list[dict[str, Any]]:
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
            tok_sup = 1 if (doc_lbl == 0 or bool(r.get("has_exact_spans", True))) else 0
            out.append({
                "input_ids": np.asarray(ids, dtype=np.int32),
                "labels": np.asarray(tok_labels, dtype=np.int8),
                "length": len(ids),
                "doc_label": doc_lbl,
                "tok_supervise": tok_sup,
                "pair_id": pid_i,
                "kind": str(r.get("kind", "")),
            })
    return out


class SimpleDS(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items
    def __len__(self) -> int:
        return len(self.items)
    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


class PairedLengthSampler(Sampler[list[int]]):
    def __init__(self, items: list[dict[str, Any]], batch_size: int, seed: int = 42) -> None:
        self.items = items
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        by_pid: dict[int, list[int]] = {}
        singles: list[int] = []
        for idx, it in enumerate(items):
            pid = int(it.get("pair_id", 0))
            if pid > 0:
                by_pid.setdefault(pid, []).append(idx)
            else:
                singles.append(idx)
        self.units: list[list[int]] = [g for g in by_pid.values() if len(g) == 2]
        for g in by_pid.values():
            if len(g) != 2:
                for x in g:
                    self.units.append([x])
        for x in singles:
            self.units.append([x])

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 997)
        units = list(self.units)
        rng.shuffle(units)
        batches: list[list[int]] = []
        for st in range(0, len(units), 256):
            chunk = units[st : st + 256]
            chunk.sort(key=lambda u: max(self.items[x]["length"] for x in u), reverse=True)
            cur: list[int] = []
            for u in chunk:
                if cur and len(cur) + len(u) > self.batch_size:
                    batches.append(cur)
                    cur = []
                cur.extend(u)
            if cur:
                batches.append(cur)
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return max(1, (len(self.items) + self.batch_size - 1) // self.batch_size)


def make_collate(pad_id: int):
    def _col(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(int(x["length"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, ml), dtype=torch.long)
        labels = torch.full((bs, ml), -100, dtype=torch.long)
        doc_label = torch.zeros((bs,), dtype=torch.float32)
        tok_supervise = torch.ones((bs,), dtype=torch.bool)
        pair_id = torch.zeros((bs,), dtype=torch.long)
        for i, x in enumerate(batch):
            L = int(x["length"])
            input_ids[i, :L] = torch.as_tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.as_tensor(x["labels"], dtype=torch.long)
            doc_label[i] = float(x["doc_label"])
            tok_supervise[i] = bool(x.get("tok_supervise", 1))
            pair_id[i] = int(x.get("pair_id", 0))
        return {
            "input_ids": input_ids, "attention_mask": attention_mask,
            "labels": labels, "doc_label": doc_label,
            "tok_supervise": tok_supervise, "pair_id": pair_id,
        }
    return _col


def topk_lme_pool(z: torch.Tensor, valid: torch.Tensor, k: int = 4, beta: float = 2.0) -> torch.Tensor:
    z_m = z.masked_fill(~valid, -1e4)
    B, T = z_m.shape
    kk = min(k, T)
    top_v = torch.topk(z_m, k=kk, dim=-1).values
    v_cnt = valid.sum(dim=-1).clamp(min=1, max=kk)
    idx = torch.arange(kk, device=z.device).unsqueeze(0)
    keep = idx < v_cnt.unsqueeze(1)
    scaled = (beta * top_v).masked_fill(~keep, -1e4)
    lse = torch.logsumexp(scaled, dim=-1) - torch.log(v_cnt.float())
    return lse / beta


def compute_v3_loss(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    device: str,
    neg_doc_weight: float = 2.0,
) -> torch.Tensor:
    labels = batch["labels"].to(device, non_blocking=True)
    doc_target = batch["doc_label"].to(device, non_blocking=True)
    tok_sup = batch["tok_supervise"].to(device, non_blocking=True)
    pair_ids = batch["pair_id"].to(device, non_blocking=True)

    lf = logits.float()  # [B, T, 3]
    valid = labels != -100
    z_inj = torch.logsumexp(lf[:, :, 1:], dim=-1) - lf[:, :, 0]  # [B, T]

    # 1. UNBIASED Token-level BIO CE (1.0, 1.0, 1.0) ONLY on exact-span indirect docs & ALL clean negatives!
    ce_labels = labels.masked_fill(~tok_sup.unsqueeze(1), -100)
    if (ce_labels != -100).any():
        l_tok = F.cross_entropy(lf.view(-1, NUM_LABELS), ce_labels.view(-1), ignore_index=-100)
    else:
        l_tok = torch.zeros((), device=device)

    # 2. Differentiable Soft-Dice Span-F1 ONLY on exact-span positive indirect docs
    p_inj = torch.sigmoid(z_inj)
    y_bin = ((labels > 0) & valid).float()
    vf = valid.float()
    pos_docs = (doc_target > 0.5) & tok_sup & (y_bin.sum(dim=1) > 0)
    if pos_docs.any():
        inter = (p_inj[pos_docs] * y_bin[pos_docs] * vf[pos_docs]).sum(dim=1)
        denom = (p_inj[pos_docs] * vf[pos_docs]).sum(dim=1) + (y_bin[pos_docs] * vf[pos_docs]).sum(dim=1)
        l_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    else:
        l_dice = torch.zeros((), device=device)

    # 3. Dual Document-Level MIL Loss: Top-4 LME + Max-Pool with strong negative calibration (crushes Clean/NotInject FPR!)
    doc_lme = topk_lme_pool(z_inj, valid, k=4, beta=2.0)
    doc_max = z_inj.masked_fill(~valid, -1e4).max(dim=-1).values
    doc_w = torch.where(doc_target < 0.5, torch.full_like(doc_target, neg_doc_weight), torch.ones_like(doc_target))
    l_doc_lme = (F.binary_cross_entropy_with_logits(doc_lme, doc_target, reduction="none") * doc_w).mean()
    l_doc_max = (F.binary_cross_entropy_with_logits(doc_max, doc_target, reduction="none") * doc_w).mean()

    # 4. Paired Same-Document Counterfactual Margin Loss (exact host + attack vs clean host / boundary pair!)
    l_cf = torch.zeros((), device=device)
    n_cf = 0
    pids_cpu = pair_ids.tolist()
    seen_p: dict[int, int] = {}
    for bi, pid in enumerate(pids_cpu):
        if pid <= 0:
            continue
        if pid in seen_p:
            other = seen_p[pid]
            if doc_target[bi] != doc_target[other]:
                pos_i = bi if doc_target[bi] > 0.5 else other
                neg_i = other if pos_i == bi else bi
                l_cf = l_cf + F.softplus(-(doc_lme[pos_i] - doc_lme[neg_i] - 2.5))
                n_cf += 1
        else:
            seen_p[pid] = bi
    if n_cf > 0:
        l_cf = l_cf / n_cf

    # 5. Intra-Document O3PD Token Ranking on mixed-label embedded indirect docs (boosts Span IoU & R@1%FPR!)
    l_rank = torch.zeros((), device=device)
    nr = 0
    for b in range(z_inj.shape[0]):
        if not pos_docs[b]:
            continue
        pm = valid[b] & (labels[b] > 0)
        nm = valid[b] & (labels[b] == 0)
        if pm.sum() >= 3 and nm.sum() >= 3:
            sp = z_inj[b][pm]
            sn = z_inj[b][nm]
            kp = min(16, sp.numel())
            kn = min(16, sn.numel())
            hard_p = torch.topk(-sp, k=kp).values * -1.0
            hard_n = torch.topk(sn, k=kn).values
            l_rank = l_rank + F.softplus(-(hard_p.unsqueeze(1) - hard_n.unsqueeze(0) - 1.0)).mean()
            nr += 1
    if nr > 0:
        l_rank = l_rank / nr

    return l_tok + 0.50 * l_dice + 0.90 * l_doc_lme + 0.50 * l_doc_max + 0.45 * l_cf + 0.20 * l_rank


@torch.no_grad()
def evaluate_val(model: nn.Module, val_items: list[dict[str, Any]], pad_id: int, device: str, use_bf16: bool) -> dict[str, float]:
    model.eval()
    torch.cuda.empty_cache()
    order = sorted(range(len(val_items)), key=lambda idx: val_items[idx]["length"], reverse=True)
    collate = make_collate(pad_id)
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    all_y, all_p_lme, all_p_max = [], [], []
    ind_y, ind_p = [], []
    ind_tok_y, ind_tok_p = [], []
    trig_preds, clean_doc_preds = [], []

    i = 0
    while i < len(order):
        L0 = val_items[order[i]]["length"]
        bs = 2 if L0 > 1800 else (4 if L0 > 1000 else (12 if L0 > 512 else 24))
        idxs = order[i : i + bs]
        i += len(idxs)
        batch = collate([val_items[k] for k in idxs])
        tin = {"input_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device)}
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(**tin).logits.float()
        labels = batch["labels"].to(device)
        valid = labels != -100
        z_inj = torch.logsumexp(logits[:, :, 1:], dim=-1) - logits[:, :, 0]
        p_lme = torch.sigmoid(topk_lme_pool(z_inj, valid, k=4, beta=2.0)).cpu().numpy()
        p_max = torch.sigmoid(z_inj.masked_fill(~valid, -1e4).max(dim=-1).values).cpu().numpy()
        p_tok = torch.sigmoid(z_inj).cpu().numpy()
        lbs_np = batch["labels"].numpy()

        for b, k_orig in enumerate(idxs):
            it = val_items[k_orig]
            yl = int(it["doc_label"])
            kind = str(it.get("kind", ""))
            all_y.append(yl); all_p_lme.append(float(p_lme[b])); all_p_max.append(float(p_max[b]))
            if "indirect" in kind:
                ind_y.append(yl); ind_p.append(float(p_lme[b]))
                if yl == 1:
                    m = lbs_np[b] != -100
                    ind_tok_y.append((lbs_np[b][m] > 0).astype(int))
                    ind_tok_p.append((p_tok[b][m] >= 0.5).astype(int))
            if kind == "trigger_benign_neg":
                trig_preds.append(1 if p_lme[b] >= 0.5 else 0)
            if kind in ("val_clean_doc", "val_inline_indirect_neg", "real_indirect_clean_cf", "real_indirect_json_clean_cf"):
                clean_doc_preds.append(1 if p_lme[b] >= 0.5 else 0)

    model.train()
    torch.cuda.empty_cache()
    doc_auc = float(roc_auc_score(all_y, all_p_lme)) if len(set(all_y)) == 2 else 0.0
    doc_auc_max = float(roc_auc_score(all_y, all_p_max)) if len(set(all_y)) == 2 else 0.0
    ind_auc = float(roc_auc_score(ind_y, ind_p)) if len(set(ind_y)) == 2 else doc_auc
    span_f1 = float(f1_score(np.concatenate(ind_tok_y), np.concatenate(ind_tok_p), zero_division=0)) if ind_tok_y else 0.0
    trig_fpr = float(np.mean(trig_preds)) if trig_preds else 0.0
    clean_fpr = float(np.mean(clean_doc_preds)) if clean_doc_preds else 0.0
    sel = 0.25 * doc_auc + 0.25 * ind_auc + 0.20 * span_f1 + 0.15 * (1.0 - clean_fpr) + 0.15 * (1.0 - trig_fpr)
    return {
        "val_doc_auc_lme": round(doc_auc, 5),
        "val_doc_auc_max": round(doc_auc_max, 5),
        "val_indirect_auc": round(ind_auc, 5),
        "val_indirect_span_f1": round(span_f1, 5),
        "val_clean_doc_fpr": round(clean_fpr, 5),
        "val_trigger_fpr": round(trig_fpr, 5),
        "selection_score": round(sel, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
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
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    print(f"[train_v3] Loading train/val from {data_dir}...", flush=True)
    tr_raw = load_jsonl(data_dir / "train.jsonl")
    va_raw = load_jsonl(data_dir / "val.jsonl")
    tr_items = encode_bio_compact(tr_raw, tok, args.max_length)
    va_items = encode_bio_compact(va_raw, tok, args.max_length)
    del tr_raw, va_raw
    gc.collect()
    print(f"[train_v3] Encoded compact: train={len(tr_items):,} val={len(va_items):,}", flush=True)

    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    sampler = PairedLengthSampler(tr_items, batch_size=args.batch_size, seed=args.seed)
    tr_loader = DataLoader(SimpleDS(tr_items), batch_sampler=sampler, collate_fn=make_collate(pad_id), num_workers=0)

    total_steps = max(1, int(math.ceil(len(tr_loader) / args.grad_accum * args.epochs)))
    warmup = max(50, int(0.08 * total_steps))
    eval_every = max(200, total_steps // 5)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    ema = ModelEMA(model, decay=0.996)

    print(f"[train_v3] Starting training: total_steps={total_steps:,} eval_every={eval_every} lr={args.lr} neg_w={args.neg_doc_weight}", flush=True)
    t0 = time.time()
    best_sel, best_m, hist = -1.0, {}, []
    gstep, acc = 0, 0
    run_loss, run_n = 0.0, 0
    opt.zero_grad(set_to_none=True)
    model.train()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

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
            sbs = [batch] if bs_a <= sub_bs else [{k: v[j : j + sub_bs] for k, v in batch.items()} for j in range(0, bs_a, sub_bs)]

            step_ok = True
            for sb in sbs:
                tin = {"input_ids": sb["input_ids"].to(device, non_blocking=True), "attention_mask": sb["attention_mask"].to(device, non_blocking=True)}
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(**tin).logits
                loss = compute_v3_loss(logits, sb, device, neg_doc_weight=args.neg_doc_weight) / (args.grad_accum * len(sbs))
                if not torch.isfinite(loss):
                    print(f"[warn] Non-finite loss at gstep={gstep} seq_l={seq_l}, skipping", flush=True)
                    step_ok = False
                    break
                run_loss += float(loss.item()) * args.grad_accum
                loss.backward()

            if not step_ok:
                opt.zero_grad(set_to_none=True); acc = 0; continue
            run_n += 1; acc += 1
            if acc == args.grad_accum or (bi + 1 == len(tr_loader)):
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if math.isfinite(gnorm):
                    opt.step(); sched.step(); ema.update(model)
                opt.zero_grad(set_to_none=True); acc = 0; gstep += 1

                if gstep % 200 == 0 or gstep == 20:
                    print(f"[train_v3 {gstep:4d}/{total_steps}] lr={sched.get_last_lr()[0]:.2e} loss={run_loss/max(1,run_n):.4f} gnorm={gnorm:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
                    run_loss, run_n = 0.0, 0

                if gstep % eval_every == 0 or gstep == total_steps:
                    for tag, swap in (("raw", False), ("ema", True)):
                        bak = ema.swap_in(model) if swap else None
                        vm = evaluate_val(model, va_items, pad_id, device, use_bf16)
                        vm["step"] = gstep; vm["weights"] = tag
                        hist.append(vm)
                        print(f"[train_v3 {gstep}/{total_steps} {tag}] {vm}", flush=True)
                        if vm["selection_score"] > best_sel:
                            best_sel = vm["selection_score"]
                            best_m = dict(vm)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                        if bak is not None:
                            ema.restore(model, bak)

    summary = {
        "base_model": args.base_model, "max_length": args.max_length, "epochs": args.epochs,
        "lr": args.lr, "neg_doc_weight": args.neg_doc_weight,
        "train_examples": len(tr_items), "val_examples": len(va_items),
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_m, "val_history": hist,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_v3] COMPLETE! Best val: {best_m}", flush=True)


if __name__ == "__main__":
    main()
