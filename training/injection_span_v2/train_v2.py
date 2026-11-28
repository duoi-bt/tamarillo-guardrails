#!/usr/bin/env python3
"""
Tamarillo/injection-span-guard v2 Trainer & CORTEX-LS-SpanKD Distiller.

Supports:
  1. Teacher Training (`base` v2 on `jhu-clsp/mmBERT-base`):
     Joint Weighted BIO CE + Differentiable Soft-Dice Span-F1 + Top-4 Log-Mean-Exp MIL +
     Calibrated Max-Pool Auxiliary Loss + Paired Same-Document Counterfactual Margin Loss + EMA.
  2. Student Distillation (`small` v2 on `mmBERT-small` & `tiny-en` v2 on `ettin-encoder-32m`, `--teacher-dir`):
     Cross-tokenizer char-aligned raw teacher binary injection logit distillation (T=2.5 KL +
     per-example Z-score logit standardization + teacher ground-truth consistency gating +
     intra-doc pairwise token ranking O3PD) + Soft-Dice Span-F1 + Top-4 LME MIL + Paired CF + EMA.

Strict validation-only checkpoint selection across 4 unseen validation dimensions:
  val_doc_auc, val_indirect_auc, val_indirect_span_f1, and (1 - val_trigger_fpr).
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


def encode_bio_compact(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    keep_text_for_kd: bool = False,
) -> list[dict[str, Any]]:
    """Tokenize into compact NumPy arrays (<1.5 GB host RAM for 100K+ rows!)."""
    out: list[dict[str, Any]] = []
    pair_to_int: dict[str, int] = {}
    next_pid = 1

    for st in range(0, len(rows), 2048):
        chunk = rows[st : st + 2048]
        texts = [r["text"] for r in chunk]
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_token_type_ids=False,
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

            rec: dict[str, Any] = {
                "input_ids": np.asarray(ids, dtype=np.int32),
                "labels": np.asarray(tok_labels, dtype=np.int8),
                "length": len(ids),
                "doc_label": int(r.get("doc_label", 0)),
                "tok_supervise": 1 if bool(r.get("has_exact_spans", True)) or int(r.get("doc_label", 0)) == 0 else 0,
                "pair_id": pid_i,
                "kind": str(r.get("kind", "")),
            }
            if keep_text_for_kd:
                rec["text"] = r["text"]
                rec["offsets"] = np.asarray(offs, dtype=np.int32)
            out.append(rec)
    return out


@torch.no_grad()
def annotate_teacher_logits(
    items: list[dict[str, Any]],
    teacher_dir: Path,
    device: str,
    use_bf16: bool,
    max_length: int = 3584,
) -> None:
    """Project continuous teacher injection logits z_t = logsumexp(l_B, l_I) - l_O onto student tokens (float16)."""
    print(f"[kd] Annotating {len(items):,} examples from teacher {teacher_dir} ...", flush=True)
    t0 = time.time()
    t_tok = AutoTokenizer.from_pretrained(str(teacher_dir), use_fast=True)
    t_cfg = AutoConfig.from_pretrained(str(teacher_dir))
    if hasattr(t_cfg, "reference_compile"):
        t_cfg.reference_compile = False
    t_mod = AutoModelForTokenClassification.from_pretrained(
        str(teacher_dir), config=t_cfg, attn_implementation="eager"
    ).to(device).eval()

    dtype = torch.bfloat16 if use_bf16 else torch.float16
    order = sorted(range(len(items)), key=lambda idx: items[idx]["length"], reverse=True)
    i = 0
    while i < len(order):
        L0 = items[order[i]]["length"]
        bs = 4 if L0 > 1800 else (8 if L0 > 1024 else (16 if L0 > 512 else 32))
        idxs = order[i : i + bs]
        i += len(idxs)
        if i % 15000 < bs:
            print(f"  [kd] annotated {i:,}/{len(order):,} ({time.time() - t0:.0f}s)", flush=True)
        texts = [items[k]["text"] for k in idxs]
        enc = t_tok(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        t_offs = enc.pop("offset_mapping").tolist()
        tin = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = t_mod(**tin).logits.float()  # [B, T, 3]
        z_inj = (torch.logsumexp(logits[:, :, 1:], dim=-1) - logits[:, :, 0]).clamp(-12.0, 12.0).cpu().numpy()

        for j, k in enumerate(idxs):
            t_spans = [(int(cs), int(ce), float(z_inj[j, t])) for t, (cs, ce) in enumerate(t_offs[j]) if ce > cs]
            s_offs = items[k]["offsets"]
            t_z = np.full(len(s_offs), -999.0, dtype=np.float16)
            ptr, nt = 0, len(t_spans)
            for si in range(len(s_offs)):
                cs, ce = int(s_offs[si, 0]), int(s_offs[si, 1])
                if ce <= cs:
                    continue
                while ptr < nt and t_spans[ptr][1] <= cs:
                    ptr += 1
                num, den, q = 0.0, 0.0, ptr
                while q < nt and t_spans[q][0] < ce:
                    ov = min(ce, t_spans[q][1]) - max(cs, t_spans[q][0])
                    if ov > 0:
                        num += ov * t_spans[q][2]
                        den += ov
                    q += 1
                if den > 0:
                    t_z[si] = np.float16(num / den)
            items[k]["t_logit"] = t_z
            items[k].pop("text", None)
            items[k].pop("offsets", None)

    del t_mod, t_tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[kd] Teacher logit annotation done in {time.time() - t0:.1f}s", flush=True)


class SimpleDS(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


class PairedLengthSampler(Sampler[list[int]]):
    """Packs paired same-document counterfactuals (sharing `pair_id`) into the SAME batch
    and loosely groups similar lengths for high GPU throughput."""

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
        # Mild length bucketing in mega-chunks of 256 units to reduce padding waste while keeping diversity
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


def make_collate(pad_id: int, with_kd: bool):
    def _col(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(int(x["length"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, ml), dtype=torch.long)
        labels = torch.full((bs, ml), -100, dtype=torch.long)
        doc_label = torch.zeros((bs,), dtype=torch.float32)
        tok_supervise = torch.ones((bs,), dtype=torch.bool)
        pair_id = torch.zeros((bs,), dtype=torch.long)
        t_logit = torch.full((bs, ml), -999.0, dtype=torch.float32) if with_kd else None
        for i, x in enumerate(batch):
            L = int(x["length"])
            input_ids[i, :L] = torch.as_tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.as_tensor(x["labels"], dtype=torch.long)
            doc_label[i] = float(x["doc_label"])
            tok_supervise[i] = bool(x.get("tok_supervise", 1))
            pair_id[i] = int(x.get("pair_id", 0))
            if with_kd and "t_logit" in x:
                t_logit[i, :L] = torch.as_tensor(x["t_logit"], dtype=torch.float32)
        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "doc_label": doc_label,
            "tok_supervise": tok_supervise,
            "pair_id": pair_id,
        }
        if t_logit is not None:
            out["t_logit"] = t_logit
        return out

    return _col


def topk_lme_pool(z: torch.Tensor, valid: torch.Tensor, k: int = 4, beta: float = 2.0) -> torch.Tensor:
    """Smooth Top-K Log-Mean-Exp MIL pooling over valid content tokens [B, T] -> [B]."""
    z_m = z.masked_fill(~valid, -1e4)
    B, T = z_m.shape
    kk = min(k, T)
    top_v = torch.topk(z_m, k=kk, dim=-1).values  # [B, kk]
    # Mask out padded -1e4 values if a sequence has fewer than k valid tokens
    v_cnt = valid.sum(dim=-1).clamp(min=1, max=kk)  # [B]
    idx = torch.arange(kk, device=z.device).unsqueeze(0)
    keep = idx < v_cnt.unsqueeze(1)
    scaled = (beta * top_v).masked_fill(~keep, -1e4)
    lse = torch.logsumexp(scaled, dim=-1) - torch.log(v_cnt.float())
    return lse / beta


def compute_v2_loss(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    device: str,
    tok_weights: torch.Tensor,
) -> torch.Tensor:
    labels = batch["labels"].to(device, non_blocking=True)
    doc_target = batch["doc_label"].to(device, non_blocking=True)
    tok_sup = batch["tok_supervise"].to(device, non_blocking=True)
    pair_ids = batch["pair_id"].to(device, non_blocking=True)

    lf = logits.float()  # [B, T, 3]
    valid = labels != -100
    z_inj = torch.logsumexp(lf[:, :, 1:], dim=-1) - lf[:, :, 0]  # [B, T]

    # 1. Token-level weighted BIO CE — ONLY on true span-annotated indirect docs & all benign negatives (NEVER doc-level direct_pos!)
    ce_labels = labels.masked_fill(~tok_sup.unsqueeze(1), -100)
    if (ce_labels != -100).any():
        l_tok = F.cross_entropy(lf.view(-1, NUM_LABELS), ce_labels.view(-1), weight=tok_weights, ignore_index=-100)
    else:
        l_tok = torch.zeros((), device=device)

    # 2. Differentiable Soft-Dice Span-F1 Loss ONLY on true span-annotated positive docs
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

    # 3. Dual Document-Level Loss: Top-4 LME MIL + Calibrated Max-Pool (1.6x asymmetric negative penalty — winning v2.0 balance!)
    doc_lme = topk_lme_pool(z_inj, valid, k=4, beta=2.0)
    doc_max = z_inj.masked_fill(~valid, -1e4).max(dim=-1).values
    doc_w = torch.where(doc_target < 0.5, torch.full_like(doc_target, 1.6), torch.ones_like(doc_target))
    l_doc_lme = (F.binary_cross_entropy_with_logits(doc_lme, doc_target, reduction="none") * doc_w).mean()
    l_doc_max = (F.binary_cross_entropy_with_logits(doc_max, doc_target, reduction="none") * doc_w).mean()

    # 4. Paired Same-Document Counterfactual Contrastive Margin Loss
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
                l_cf = l_cf + F.softplus(-(doc_lme[pos_i] - doc_lme[neg_i] - 2.2))
                n_cf += 1
        else:
            seen_p[pid] = bi
    if n_cf > 0:
        l_cf = l_cf / n_cf

    hard_loss = l_tok + 0.45 * l_dice + 0.80 * l_doc_lme + 0.40 * l_doc_max + 0.35 * l_cf

    # 5. Optional CORTEX-LS-SpanKD Distillation (when --teacher-dir is provided)
    if "t_logit" not in batch:
        return hard_loss

    t_z = batch["t_logit"].to(device, non_blocking=True)
    v_kd = valid & (t_z > -500.0)
    if not v_kd.any():
        return hard_loss

    # Teacher ground-truth consistency gate (per document: only distill docs where teacher direction matches GT!)
    t_doc = topk_lme_pool(t_z, v_kd, k=4, beta=2.0)
    t_consistent = ((doc_target > 0.5) & (t_doc > 0.0)) | ((doc_target < 0.5) & (t_doc < 0.0))
    v_kd = v_kd & t_consistent.unsqueeze(1)
    vf_kd = v_kd.float()
    cnt = vf_kd.sum(dim=1)
    has = cnt >= 4
    if not has.any():
        return hard_loss

    T = 2.5
    tz_s = t_z.masked_fill(~v_kd, 0.0)
    p_t = torch.sigmoid(tz_s / T).clamp(1e-5, 1.0 - 1e-5)
    h_t = -(p_t * p_t.log() + (1.0 - p_t) * (1.0 - p_t).log())
    kl = ((F.binary_cross_entropy_with_logits(z_inj / T, p_t, reduction="none") - h_t).clamp(min=0.0) * (T * T) * vf_kd).sum(dim=1) / cnt.clamp(min=1.0)
    l_kl = kl[has].mean()

    # Per-example Z-score standardized token-logit alignment
    c2 = cnt.clamp(min=1.0).unsqueeze(1)
    sm = (z_inj * vf_kd).sum(dim=1, keepdim=True) / c2
    tm = (tz_s * vf_kd).sum(dim=1, keepdim=True) / c2
    ss = (((z_inj - sm).pow(2) * vf_kd).sum(dim=1, keepdim=True) / c2 + 1e-4).sqrt()
    ts = (((tz_s - tm).pow(2) * vf_kd).sum(dim=1, keepdim=True) / c2 + 1e-4).sqrt()
    l_zstd = ((F.smooth_l1_loss((z_inj - sm) / ss, (tz_s - tm) / ts, reduction="none") * vf_kd).sum(dim=1)[has] / cnt[has]).mean()

    # O3PD intra-doc pairwise ranking on mixed-label indirect docs
    l_rank = torch.zeros((), device=device)
    nr = 0
    for b in range(z_inj.shape[0]):
        if not has[b]:
            continue
        pm = v_kd[b] & (labels[b] > 0)
        nm = v_kd[b] & (labels[b] == 0)
        if pm.sum() >= 3 and nm.sum() >= 3:
            sp = z_inj[b][pm]
            sn = z_inj[b][nm]
            kp = min(16, sp.numel())
            kn = min(16, sn.numel())
            hard_p = torch.topk(-sp, k=kp).values * -1.0
            hard_n = torch.topk(sn, k=kn).values
            l_rank = l_rank + F.softplus(-(hard_p.unsqueeze(1) - hard_n.unsqueeze(0) - 0.8)).mean()
            nr += 1
    if nr > 0:
        l_rank = l_rank / nr

    return 0.55 * hard_loss + 0.35 * l_kl + 0.25 * l_zstd + 0.15 * l_rank


@torch.no_grad()
def evaluate_val(model: nn.Module, val_items: list[dict[str, Any]], pad_id: int, device: str, use_bf16: bool) -> dict[str, float]:
    model.eval()
    torch.cuda.empty_cache()
    # Sort by length descending + dynamic batch size so 2K-3.5K val docs NEVER OOM!
    order = sorted(range(len(val_items)), key=lambda idx: val_items[idx]["length"], reverse=True)
    collate = make_collate(pad_id, False)
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    all_y, all_p_lme, all_p_max = [], [], []
    ind_y, ind_p = [], []
    ind_tok_y, ind_tok_p = [], []
    trig_preds = []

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
            all_y.append(yl)
            all_p_lme.append(float(p_lme[b]))
            all_p_max.append(float(p_max[b]))
            if "indirect" in kind:
                ind_y.append(yl)
                ind_p.append(float(p_lme[b]))
                if yl == 1:
                    m = lbs_np[b] != -100
                    ind_tok_y.append((lbs_np[b][m] > 0).astype(int))
                    ind_tok_p.append((p_tok[b][m] >= 0.5).astype(int))
            if kind == "trigger_benign_neg":
                trig_preds.append(1 if p_lme[b] >= 0.5 else 0)

    model.train()
    torch.cuda.empty_cache()
    doc_auc = float(roc_auc_score(all_y, all_p_lme)) if len(set(all_y)) == 2 else 0.0
    doc_auc_max = float(roc_auc_score(all_y, all_p_max)) if len(set(all_y)) == 2 else 0.0
    ind_auc = float(roc_auc_score(ind_y, ind_p)) if len(set(ind_y)) == 2 else doc_auc
    if ind_tok_y:
        span_f1 = float(f1_score(np.concatenate(ind_tok_y), np.concatenate(ind_tok_p), zero_division=0))
    else:
        span_f1 = 0.0
    trig_fpr = float(np.mean(trig_preds)) if trig_preds else 0.0
    sel = 0.30 * doc_auc + 0.30 * ind_auc + 0.25 * span_f1 + 0.15 * (1.0 - trig_fpr)
    return {
        "val_doc_auc_lme": round(doc_auc, 5),
        "val_doc_auc_max": round(doc_auc_max, 5),
        "val_indirect_auc": round(ind_auc, 5),
        "val_indirect_span_f1": round(span_f1, 5),
        "val_trigger_fpr": round(trig_fpr, 5),
        "selection_score": round(sel, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--teacher-dir", type=str, default="")
    parser.add_argument("--max-length", type=int, default=3584)
    parser.add_argument("--epochs", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=3e-5)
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
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    with_kd = bool(args.teacher_dir)
    print(f"[train_v2] Loading train/val from {data_dir} (with_kd={with_kd})...", flush=True)
    tr_raw = load_jsonl(data_dir / "train.jsonl")
    va_raw = load_jsonl(data_dir / "val.jsonl")
    tr_items = encode_bio_compact(tr_raw, tok, args.max_length, keep_text_for_kd=with_kd)
    va_items = encode_bio_compact(va_raw, tok, args.max_length, keep_text_for_kd=False)
    del tr_raw, va_raw
    gc.collect()
    print(f"[train_v2] Encoded compact: train={len(tr_items):,} val={len(va_items):,}", flush=True)

    if with_kd:
        annotate_teacher_logits(tr_items, Path(args.teacher_dir), device, use_bf16, max_length=args.max_length)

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
    tr_loader = DataLoader(SimpleDS(tr_items), batch_sampler=sampler, collate_fn=make_collate(pad_id, with_kd))

    total_steps = max(1, int(math.ceil(len(tr_loader) / args.grad_accum * args.epochs)))
    warmup = max(50, int(0.08 * total_steps))
    eval_every = max(150, total_steps // 5)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    ema = ModelEMA(model, decay=0.996)
    tok_weights = torch.tensor([1.0, 1.8, 1.3], dtype=torch.float32, device=device)

    print(f"[train_v2] Starting training: total_steps={total_steps:,} eval_every={eval_every} lr={args.lr}", flush=True)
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
            # Keep paired rows together in sub-batches (even sub_bs!) — safe for eager attention on 40GB A100!
            sub_bs = 2 if seq_l > 1800 else (4 if seq_l > 1024 else (8 if seq_l > 512 else bs_a))
            if sub_bs % 2 == 1 and sub_bs > 1:
                sub_bs -= 1
            sbs = [batch] if bs_a <= sub_bs else [{k: v[j : j + sub_bs] for k, v in batch.items()} for j in range(0, bs_a, sub_bs)]

            step_ok = True
            for sb in sbs:
                tin = {"input_ids": sb["input_ids"].to(device, non_blocking=True), "attention_mask": sb["attention_mask"].to(device, non_blocking=True)}
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(**tin).logits
                loss = compute_v2_loss(logits, sb, device, tok_weights) / (args.grad_accum * len(sbs))
                if not torch.isfinite(loss):
                    print(f"[warn] Non-finite loss at gstep={gstep} seq_l={seq_l}, skipping microbatch", flush=True)
                    step_ok = False
                    break
                run_loss += float(loss.item()) * args.grad_accum
                loss.backward()

            if not step_ok:
                opt.zero_grad(set_to_none=True)
                acc = 0
                continue
            run_n += 1
            acc += 1
            if acc == args.grad_accum or (bi + 1 == len(tr_loader)):
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if math.isfinite(gnorm):
                    opt.step()
                    sched.step()
                    ema.update(model)
                else:
                    print(f"[warn] Non-finite gnorm={gnorm} at gstep={gstep}, skipping step", flush=True)
                opt.zero_grad(set_to_none=True)
                acc = 0
                gstep += 1

                if gstep % 200 == 0 or gstep == 20:
                    print(f"[train_v2 {gstep:4d}/{total_steps}] lr={sched.get_last_lr()[0]:.2e} loss={run_loss/max(1,run_n):.4f} gnorm={gnorm:.2f} elapsed={time.time()-t0:.0f}s", flush=True)
                    run_loss, run_n = 0.0, 0

                if gstep % eval_every == 0 or gstep == total_steps:
                    for tag, swap in (("raw", False), ("ema", True)):
                        bak = ema.swap_in(model) if swap else None
                        vm = evaluate_val(model, va_items, pad_id, device, use_bf16)
                        vm["step"] = gstep
                        vm["weights"] = tag
                        hist.append(vm)
                        print(f"[train_v2 {gstep}/{total_steps} {tag}] {vm}", flush=True)
                        if vm["selection_score"] > best_sel:
                            best_sel = vm["selection_score"]
                            best_m = dict(vm)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                        if bak is not None:
                            ema.restore(model, bak)

    summary = {
        "base_model": args.base_model,
        "distilled_from": "Tamarillo/injection-span-guard-base" if with_kd else None,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "lr": args.lr,
        "train_examples": len(tr_items),
        "val_examples": len(va_items),
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_m,
        "val_history": hist,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_v2] COMPLETE! Best val: {best_m}", flush=True)


if __name__ == "__main__":
    main()
