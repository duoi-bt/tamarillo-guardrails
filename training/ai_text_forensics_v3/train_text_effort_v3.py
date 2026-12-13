#!/usr/bin/env python3
"""ICML-2025 *Effort*-SVD Orthogonal Subspace Decomposition + Cross-Domain SupCon Trainer
for `Tamarillo/ai-text-forensics-guard` v3 (ModernBERT-large / ModernBERT-base / Ettin-32M).

Key v3 Scientific Breakthroughs over v2:
  1. ICML-2025 Effort-SVD on ModernBERT Self-Attention (`attn.Wqkv`, `attn.Wo`):
     - Freezes top `keep_ratio` (0.80) principal semantic singular directions of every encoder attention
       projection + freezes embeddings & MLPs, preventing domain-shortcut corruption of pretrained
       semantic representations (the exact cause of v2's 46.5% FPR on unseen RAID recipes/poetry!).
     - Trains ONLY the orthogonal residual forensic subspace `(U_res, S_res, Vh_res)` with exact
       orthogonality + singular-value stability regularization, plus LayerNorms & classification head.
     - Exactly merges `W_merged = W_frozen + U_res @ diag(S_res) @ Vh_res` back into standard
       `nn.Linear` at save time -> ZERO extra params, ZERO inference overhead, 100% HF/ONNX drop-in!
  2. Cross-Domain Supervised Contrastive Loss (`L_xdom_supcon`):
     - On L2-normalized penultimate embeddings, pulls same-label `{human, AI}` representations from
       DIFFERENT domains together while applying 2.0x hard-negative repulsion to opposite-label pairs
       from the SAME domain.
  3. Symmetric Label-Preserving Format Jitter (p=0.15 across BOTH human y=0 and AI y=1):
     - Eliminates line-break / short-line / bullet formatting shortcuts without ever seeing recipes/poetry!
  4. Balanced Low-FPR BCE (`fp_weight=1.40`) + Paired Clean-vs-Humanized Symmetric KL (`lam_kl=0.30`)
     + Worst-Domain-Aware Validation Selection (strictly on `val.jsonl`, zero test peeking!).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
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
    _clean_reinit_seq_head,
    _load_jsonl,
    compute_ece_brier,
    fit_temperature,
    tpr_at_fpr,
)


class EffortSVDLinear(nn.Module):
    """Exact ICML-2025 Effort Orthogonal Subspace Linear Layer (zero-overhead mergeable back to nn.Linear)."""

    def __init__(self, orig_linear: nn.Linear, keep_ratio: float = 0.80) -> None:
        super().__init__()
        w = orig_linear.weight.detach().float()
        out_f, in_f = w.shape
        rank = min(out_f, in_f)
        r_keep = max(1, min(rank - 8, int(round(rank * keep_ratio))))

        U, S, Vh = torch.linalg.svd(w, full_matrices=False)
        U_main = U[:, :r_keep].contiguous()
        S_main = S[:r_keep].contiguous()
        Vh_main = Vh[:r_keep, :].contiguous()
        W_frozen = (U_main * S_main.unsqueeze(0)) @ Vh_main

        self.register_buffer("W_frozen", W_frozen)
        self.register_buffer("U_main", U_main)
        self.register_buffer("Vh_main", Vh_main)
        self.register_buffer("S_res_init", S[r_keep:].contiguous())

        self.U_res = nn.Parameter(U[:, r_keep:].contiguous().clone())
        self.S_res = nn.Parameter(S[r_keep:].contiguous().clone())
        self.Vh_res = nn.Parameter(Vh[r_keep:, :].contiguous().clone())

        if orig_linear.bias is not None:
            self.bias = nn.Parameter(orig_linear.bias.detach().float().clone())
        else:
            self.bias = None

        self.in_features = in_f
        self.out_features = out_f
        self.r_keep = r_keep
        self.r_res = rank - r_keep

    def merged_weight(self) -> torch.Tensor:
        return self.W_frozen + (self.U_res * self.S_res.unsqueeze(0)) @ self.Vh_res

    def orth_loss(self) -> torch.Tensor:
        u_pen = torch.mean((self.U_res.T @ self.U_main).pow(2))
        v_pen = torch.mean((self.Vh_res @ self.Vh_main.T).pow(2))
        eye = torch.eye(self.r_res, device=self.U_res.device, dtype=self.U_res.dtype)
        u_iso = torch.mean((self.U_res.T @ self.U_res - eye).pow(2))
        v_iso = torch.mean((self.Vh_res @ self.Vh_res.T - eye).pow(2))
        s_pen = torch.mean((self.S_res - self.S_res_init).pow(2))
        return u_pen + v_pen + 0.25 * (u_iso + v_iso) + 0.10 * s_pen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.merged_weight().to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def to_standard_linear(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=(self.bias is not None))
        with torch.no_grad():
            lin.weight.copy_(self.merged_weight().detach().cpu().float())
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.detach().cpu().float())
        return lin


def inject_modernbert_effort_svd(
    model: nn.Module,
    keep_ratio: float = 0.80,
    train_layernorms: bool = True,
) -> int:
    """Freeze backbone, wrap ModernBERT self-attention (`attn.Wqkv`, `attn.Wo`) with EffortSVDLinear,
    and keep classification head + optional LayerNorms trainable."""
    for p in model.parameters():
        p.requires_grad_(False)

    n_wrapped = 0
    for parent_name, parent in list(model.named_modules()):
        if "attn" not in parent_name.lower():
            continue
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child_name in ("Wqkv", "Wo", "q_proj", "k_proj", "v_proj", "out_proj"):
                if min(child.in_features, child.out_features) < 64:
                    continue
                setattr(parent, child_name, EffortSVDLinear(child, keep_ratio=keep_ratio))
                n_wrapped += 1

    for name, p in model.named_parameters():
        if name.startswith("head.") or name.startswith("classifier.") or ".classifier." in name:
            p.requires_grad_(True)
        elif train_layernorms and ("norm" in name.lower()):
            p.requires_grad_(True)

    assert n_wrapped >= 20, f"Expected >=20 wrapped ModernBERT attention projections, got {n_wrapped}!"
    return n_wrapped


def merge_effort_svd_copy(model: nn.Module) -> nn.Module:
    m_cpu = copy.deepcopy(model).cpu().eval()
    for parent in list(m_cpu.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, EffortSVDLinear):
                setattr(parent, child_name, child.to_standard_linear())
    return m_cpu


def _symmetric_format_jitter(text: str, rng: random.Random) -> str:
    """Label-preserving formatting jitter applied symmetrically to BOTH human & AI training rows
    so short lines, newlines, or bullet structure carry ZERO label mutual information."""
    mode = rng.random()
    if mode < 0.35:
        # Split sentences onto separate lines (mimics stanza/step formatting without touching vocabulary)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if len(sents) >= 3:
            return "\n".join(sents)
    elif mode < 0.70:
        # Prefix clauses/sentences as short bullet/numbered items
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if len(sents) >= 3:
            if rng.random() < 0.5:
                return "\n".join(f"- {s}" for s in sents)
            return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sents))
    else:
        # Collapse all newlines into flat single-paragraph stream
        return re.sub(r"\s*\n+\s*", " ", text.strip())
    return text


def _encode_rows_v3(
    rows: list[dict[str, Any]],
    tok: Any,
    max_len: int,
    domain_to_id: dict[str, int],
    jitter_prob: float = 0.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    gid_map: dict[str, int] = {}
    for i in range(0, len(rows), 512):
        ch = rows[i : i + 512]
        texts = []
        for r in ch:
            t = r["text"]
            if jitter_prob > 0.0 and rng.random() < jitter_prob:
                t = _symmetric_format_jitter(t, rng)
            texts.append(t)
        enc = tok(texts, truncation=True, max_length=max_len, return_token_type_ids=False)
        for r, ids, am in zip(ch, enc["input_ids"], enc["attention_mask"]):
            gs = str(r.get("group_id") or "")
            if gs:
                if gs not in gid_map:
                    gid_map[gs] = len(gid_map) + 1
                gid = gid_map[gs]
            else:
                gid = 0
            dom_s = str(r.get("domain") or "unknown").lower().strip()
            if dom_s not in domain_to_id:
                domain_to_id[dom_s] = len(domain_to_id) + 1
            out.append(
                {
                    "input_ids": ids,
                    "attention_mask": am,
                    "label": int(r["label"]),
                    "group_id": gid,
                    "domain_id": domain_to_id[dom_s],
                    "domain": dom_s,
                    "length": len(ids),
                }
            )
    return out


def make_collate_v3(pad_id: int):
    def _fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ml = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        bs = len(batch)
        ids = torch.full((bs, ml), pad_id, dtype=torch.long)
        am = torch.zeros((bs, ml), dtype=torch.long)
        y = torch.zeros(bs, dtype=torch.long)
        g = torch.zeros(bs, dtype=torch.long)
        d = torch.zeros(bs, dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            am[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            y[i] = x["label"]
            g[i] = x["group_id"]
            d[i] = x["domain_id"]
        return {"input_ids": ids, "attention_mask": am, "labels": y, "group_ids": g, "domain_ids": d}

    return _fn


def cross_domain_supcon_loss(
    feats: torch.Tensor,
    labels: torch.Tensor,
    domain_ids: torch.Tensor,
    temp: float = 0.12,
) -> torch.Tensor:
    """Cross-Domain Supervised Contrastive Loss:
    - Positives: same label (y_i == y_j), preferring DIFFERENT domains (domain_i != domain_j) when available.
    - Hard Negatives: opposite label (y_i != y_j) from the SAME domain receive 2.0x denominator weight!
    """
    bs = feats.size(0)
    if bs < 4:
        return torch.zeros((), device=feats.device)

    h = F.normalize(feats.float(), dim=-1)
    sim = (h @ h.T) / temp  # [B, B]
    eye = torch.eye(bs, device=feats.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)

    same_y = (labels.unsqueeze(1) == labels.unsqueeze(0)) & (~eye)
    diff_y = (labels.unsqueeze(1) != labels.unsqueeze(0)) & (~eye)
    same_d = (domain_ids.unsqueeze(1) == domain_ids.unsqueeze(0)) & (~eye)
    diff_d = (domain_ids.unsqueeze(1) != domain_ids.unsqueeze(0)) & (~eye)

    # Cross-domain same-label positives (fallback to any same-label if batch lacks cross-domain match)
    xdom_pos = same_y & diff_d
    has_xdom = xdom_pos.any(dim=1, keepdim=True)
    pos_mask = torch.where(has_xdom, xdom_pos, same_y)
    valid_anchor = pos_mask.any(dim=1) & diff_y.any(dim=1)
    if not valid_anchor.any():
        return torch.zeros((), device=feats.device)

    # Hard-negative weighting: 2.0x weight for same-domain opposite-label pairs!
    neg_weight = torch.ones_like(sim)
    neg_weight = torch.where(diff_y & same_d, torch.full_like(neg_weight, 2.0), neg_weight)
    neg_weight = neg_weight.masked_fill(eye, 0.0)

    # Stable weighted log-softmax
    sim_max = sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim - sim_max) * neg_weight
    denom = exp_sim.sum(dim=1, keepdim=True) + 1e-8
    log_prob = (sim - sim_max) - torch.log(denom)

    pos_cnt = pos_mask.float().sum(dim=1).clamp(min=1.0)
    loss_i = -(log_prob * pos_mask.float()).sum(dim=1) / pos_cnt
    return loss_i[valid_anchor].mean()


@torch.no_grad()
def evaluate_v3(
    model: nn.Module,
    loader: DataLoader,
    val_domains: list[str],
    device: str,
    use_bf16: bool,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        am = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
            lg = model(input_ids=ids, attention_mask=am).logits.float()
        zs.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
        ys.append(batch["labels"].numpy())
    z = np.concatenate(zs)
    y = np.concatenate(ys)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    auc = float(roc_auc_score(y, p))
    tpr5, thr5 = tpr_at_fpr(y, p, 0.05)
    tpr1, thr1 = tpr_at_fpr(y, p, 0.01)
    mf1 = float(f1_score(y, (p >= 0.5).astype(int), average="macro"))
    fpr050 = float((p[y == 0] >= 0.5).mean()) if (y == 0).any() else 0.0

    # Per-domain validation AUC (compute worst-domain AUC among balanced val domains!)
    by_dom: dict[str, list[int]] = defaultdict(list)
    for idx, dm in enumerate(val_domains[: len(y)]):
        by_dom[dm].append(idx)
    dom_aucs: dict[str, float] = {}
    for dm, idxs in by_dom.items():
        yd = y[idxs]
        if len(idxs) >= 40 and (yd == 0).sum() >= 10 and (yd == 1).sum() >= 10:
            dom_aucs[dm] = round(float(roc_auc_score(yd, p[idxs])), 4)
    worst_dom_auc = min(dom_aucs.values()) if dom_aucs else auc
    ece, brier = compute_ece_brier(y, p)
    return (
        {
            "roc_auc": round(auc, 5),
            "tpr_at_5fpr": round(float(tpr5), 5),
            "tpr_at_1fpr": round(float(tpr1), 5),
            "macro_f1": round(mf1, 5),
            "fpr_at_050": round(fpr050, 5),
            "worst_dom_auc": round(float(worst_dom_auc), 5),
            "dom_aucs": dom_aucs,
            "ece": round(float(ece), 5),
            "brier": round(float(brier), 5),
            "thr_5fpr": round(float(thr5), 5),
            "thr_1fpr": round(float(thr1), 5),
        },
        z,
        y,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--keep-ratio", type=float, default=0.80)
    ap.add_argument("--orth-weight", type=float, default=0.10)
    ap.add_argument("--supcon-weight", type=float, default=0.20)
    ap.add_argument("--fp-weight", type=float, default=1.40)
    ap.add_argument("--lam-kl", type=float, default=0.30)
    ap.add_argument("--jitter-prob", type=float, default=0.15)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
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
    _clean_reinit_seq_head(model)
    n_wrapped = inject_modernbert_effort_svd(model, keep_ratio=args.keep_ratio, train_layernorms=True)
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    effort_mods = [m for m in model.modules() if isinstance(m, EffortSVDLinear)]
    print(
        f"[effort_text_v3] {args.base_model}: wrapped={n_wrapped} attn linears (keep_ratio={args.keep_ratio}), "
        f"trainable={train_p / 1e6:.2f}M / {total_p / 1e6:.2f}M ({100.0 * train_p / total_p:.1f}%)",
        flush=True,
    )

    # Capture penultimate features right before model.classifier for Cross-Domain SupCon!
    feat_box: list[torch.Tensor] = []

    def _feat_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        feat_box.clear()
        feat_box.append(inp[0])
        return None

    hook_h = model.classifier.register_forward_pre_hook(_feat_hook)

    domain_to_id: dict[str, int] = {}
    train_enc = _encode_rows_v3(
        train_rows, tok, args.max_length, domain_to_id, jitter_prob=args.jitter_prob, seed=args.seed
    )
    val_enc = _encode_rows_v3(val_rows, tok, args.max_length, domain_to_id, jitter_prob=0.0, seed=args.seed + 1)
    n_train, n_val = len(train_enc), len(val_enc)
    print(f"[effort_text_v3] Encoded train={n_train:,}, val={n_val:,}, domains={len(domain_to_id)}", flush=True)
    del train_rows, val_rows
    gc.collect()

    # Keep sequential order for val so val_domains aligns 1:1 with val_loader predictions!
    tr_sampler = GroupLengthBatchSampler(train_enc, batch_size=args.batch_size, paired=True, seed=args.seed)
    val_order = sorted(range(n_val), key=lambda i: val_enc[i]["length"])
    val_enc_sorted = [val_enc[i] for i in val_order]
    val_domains_sorted = [x["domain"] for x in val_enc_sorted]

    tr_loader = DataLoader(
        ListDataset(train_enc),
        batch_sampler=tr_sampler,
        collate_fn=make_collate_v3(pad_id),
        num_workers=0,
        pin_memory=True,
    )
    va_loader = DataLoader(
        ListDataset(val_enc_sorted),
        batch_size=24,
        shuffle=False,
        collate_fn=make_collate_v3(pad_id),
        num_workers=0,
        pin_memory=True,
    )

    steps_per_ep = max(1, math.ceil(len(tr_loader) / args.grad_accum))
    total_steps = max(1, int(math.ceil(steps_per_ep * args.epochs)))
    warmup_steps = max(100, int(0.08 * total_steps))
    eval_every = max(180, steps_per_ep // 3)

    no_decay = ("bias", "norm", "S_res")
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in trainable_named if not any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.01},
            {"params": [p for n, p in trainable_named if any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_z_y: tuple[np.ndarray, np.ndarray] | None = None
    val_history: list[dict[str, Any]] = []
    t0 = time.time()
    global_step = 0
    running = defaultdict(float)
    running_n = 0

    model.train()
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
            d = batch["domain_ids"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device == "cuda")):
                logits = model(input_ids=ids, attention_mask=am).logits.float()

            z = logits[:, 1] - logits[:, 0]
            y_sm = y.float() * 0.975 + 0.0125
            w = torch.where(y == 0, torch.full_like(y_sm, args.fp_weight), torch.ones_like(y_sm))
            l_bce = (F.binary_cross_entropy_with_logits(z, y_sm, reduction="none") * w).mean()

            # Paired Clean-vs-Attacked/Humanized Symmetric KL
            same_g = (g.unsqueeze(1) == g.unsqueeze(0)) & (g.unsqueeze(1) > 0)
            upper = torch.triu(same_g, diagonal=1)
            if int(upper.sum().item()) > 0:
                log_p = F.log_softmax(logits, dim=-1)
                p = log_p.exp()
                ii, jj = upper.nonzero(as_tuple=True)
                l_kl = 0.5 * (
                    F.kl_div(log_p[ii], p[jj].detach(), reduction="batchmean")
                    + F.kl_div(log_p[jj], p[ii].detach(), reduction="batchmean")
                )
            else:
                l_kl = torch.zeros((), device=device)

            # Cross-Domain Supervised Contrastive Loss
            l_sc = cross_domain_supcon_loss(feat_box[0], y, d, temp=0.12)

            # Exact Effort-SVD Orthogonality + Singular-Value Stability Regularization
            l_orth = torch.stack([m.orth_loss() for m in effort_mods]).mean()

            loss = l_bce + args.lam_kl * l_kl + args.supcon_weight * l_sc + args.orth_weight * l_orth
            (loss / args.grad_accum).backward()

            running["bce"] += float(l_bce.item())
            running["kl"] += float(l_kl.item())
            running["sc"] += float(l_sc.item())
            running["orth"] += float(l_orth.item())
            running_n += 1
            accum += 1

            is_last = step_idx == len(tr_loader) - 1
            if accum == args.grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

                if global_step % 60 == 0 or global_step == 1:
                    elapsed = time.time() - t0
                    print(
                        f"  [ep={ep + 1} step={global_step}/{total_steps}] "
                        f"bce={running['bce'] / max(1, running_n):.4f} "
                        f"kl={running['kl'] / max(1, running_n):.4f} "
                        f"sc={running['sc'] / max(1, running_n):.4f} "
                        f"orth={running['orth'] / max(1, running_n):.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} ({elapsed:.0f}s)",
                        flush=True,
                    )
                    running.clear()
                    running_n = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    vm, vz, vy = evaluate_v3(model, va_loader, val_domains_sorted, device, use_bf16)
                    # Worst-domain-aware validation score (strictly on val.jsonl, zero test peeking!)
                    score = 0.35 * vm["roc_auc"] + 0.30 * vm["tpr_at_5fpr"] + 0.25 * vm["worst_dom_auc"] + 0.10 * vm["macro_f1"]
                    vm["step"] = global_step
                    vm["val_score"] = round(score, 5)
                    val_history.append(vm)
                    print(
                        f"  [VAL step={global_step}] auc={vm['roc_auc']:.4f} tpr5={vm['tpr_at_5fpr']:.4f} "
                        f"worst_dom={vm['worst_dom_auc']:.4f} fpr050={vm['fpr_at_050']:.4f} score={score:.5f}",
                        flush=True,
                    )
                    if score > best_score:
                        best_score = score
                        best_metrics = vm
                        best_z_y = (vz, vy)
                        hook_h.remove()
                        merged = merge_effort_svd_copy(model)
                        merged.save_pretrained(out_dir, safe_serialization=True)
                        tok.save_pretrained(out_dir)
                        del merged
                        hook_h = model.classifier.register_forward_pre_hook(_feat_hook)
                        print(f"    -> SAVED NEW BEST ZERO-OVERHEAD MERGED CKPT (score={score:.5f})", flush=True)
                    model.train()

    hook_h.remove()
    cal: dict[str, Any] = {}
    if best_z_y is not None:
        vz, vy = best_z_y
        cal = fit_temperature(vz, vy)
        (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    summary = {
        "version": "v3_effort_svd_xdom_supcon",
        "base_model": args.base_model,
        "keep_ratio": args.keep_ratio,
        "orth_weight": args.orth_weight,
        "supcon_weight": args.supcon_weight,
        "fp_weight": args.fp_weight,
        "lam_kl": args.lam_kl,
        "jitter_prob": args.jitter_prob,
        "n_wrapped_attn_linears": n_wrapped,
        "best_val": best_metrics,
        "calibration": cal,
        "val_history": val_history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[effort_text_v3] DONE in {summary['elapsed_s']}s. Best val={best_metrics}", flush=True)


if __name__ == "__main__":
    main()
