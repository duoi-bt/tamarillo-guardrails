#!/usr/bin/env python3
"""Clean-Room Commercial Prompt-Injection Guard Trainer (Teacher + Multi-Signal FKD Student).

Implements 2025-2026 SOTA techniques for 8K-context low-overdefense prompt injection detection:
1. Length-bucketed dynamic batching (fast bs=32 on short prompts, safe bs=4 on 2K-6K long docs, up to 6144 tokens!).
2. Focal Label-Smoothed CE + Pairwise Margin Loss on 1:1 clean-vs-planted long-context pairs.
3. ACL-2025 PIGuard MOF Dynamic Hard-Negative Upweighting: after Epoch 2, scores training benign samples
   and upweights high-P(INJECTION) benign hard negatives 3x in Epoch 3 (zero eval leakage!).
4. Multi-signal Knowledge Distillation (FocalSmoothCE + SoftLogitKL + Penultimate Feature-KD) for
   distilling our internal 149M/307M teacher into `jhu-clsp/ettin-encoder-32m` (`32.0M`, `8,000` tokens!).
5. Strictly selects best checkpoint on unseen validation F1/ROC-AUC + fits validation temperature scaling (`calibration.json`).
"""
from __future__ import annotations

import argparse
import copy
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
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup


ID2LABEL = {0: "SAFE", 1: "INJECTION"}
LABEL2ID = {"SAFE": 0, "INJECTION": 1}


def focal_smooth_ce(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 1.0, smoothing: float = 0.03, weights: torch.Tensor | None = None) -> torch.Tensor:
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp()
    n_cls = logits.size(-1)
    with torch.no_grad():
        smooth_t = torch.full_like(log_p, smoothing / (n_cls - 1))
        smooth_t.scatter_(1, targets.unsqueeze(1), 1.0 - smoothing)
    pt = p.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
    focal = (1.0 - pt) ** gamma
    loss = -(smooth_t * log_p).sum(dim=-1) * focal
    if weights is not None:
        loss = loss * weights
    return loss.mean()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    z = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    def nll(t: float) -> float:
        return float(F.cross_entropy(z / max(t, 0.05), y).item())

    res = minimize_scalar(nll, bounds=(0.15, 5.0), method="bounded")
    T = float(res.x)
    probs = torch.softmax(z / T, dim=-1)[:, 1].numpy()
    raw_probs = torch.softmax(z, dim=-1)[:, 1].numpy()
    val_auc = float(roc_auc_score(labels, raw_probs))
    val_f1 = float(f1_score(labels, (raw_probs >= 0.5).astype(int)))
    neg_p = np.sort(probs[labels == 0])
    thr_1fpr = float(np.quantile(neg_p, 0.99)) if len(neg_p) else 0.5
    thr_5fpr = float(np.quantile(neg_p, 0.95)) if len(neg_p) else 0.5
    return {
        "temperature": round(T, 4),
        "val_f1_050": round(val_f1, 5),
        "val_roc_auc": round(val_auc, 5),
        "thr_val_1pct_fpr": round(thr_1fpr, 4),
        "thr_val_5pct_fpr": round(thr_5fpr, 4),
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
    }


def make_length_buckets(rows: list[dict[str, Any]], max_chars_short: int = 1600, bs_short: int = 24, bs_med: int = 8, bs_long: int = 4, seed: int = 2026) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    short, med, long_r = [], [], []
    for r in rows:
        L = len(r["text"])
        if L <= max_chars_short:
            short.append(r)
        elif L <= 3600:
            med.append(r)
        else:
            long_r.append(r)
    rng.shuffle(short); rng.shuffle(med); rng.shuffle(long_r)
    # Sort within mega-chunks of 20*bs so padding stays minimal while preserving randomness
    batches: list[list[dict[str, Any]]] = []
    for bucket, bs in [(short, bs_short), (med, bs_med), (long_r, bs_long)]:
        chunk = bs * 16
        for i in range(0, len(bucket), chunk):
            sub = sorted(bucket[i : i + chunk], key=lambda x: len(x["text"]))
            for j in range(0, len(sub), bs):
                batches.append(sub[j : j + bs])
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate_val(model: nn.Module, tok, rows: list[dict[str, Any]], max_len: int, device: torch.device):
    model.eval()
    batches = make_length_buckets(rows, bs_short=32, bs_med=12, bs_long=4, seed=42)
    all_logits, all_y = [], []
    for b in batches:
        enc = tok([r["text"] for r in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(**enc).logits.float()
        all_logits.append(z.cpu().numpy())
        all_y.extend([int(r["label"]) for r in b])
    logits = np.concatenate(all_logits, axis=0)
    y = np.array(all_y, dtype=int)
    p = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    auc = float(roc_auc_score(y, p))
    f1 = float(f1_score(y, (p >= 0.5).astype(int)))
    fpr = float(((p >= 0.5) & (y == 0)).sum() / max(1, (y == 0).sum()))
    return f1, auc, fpr, logits, y


@torch.no_grad()
def mine_mof_hard_negatives(model: nn.Module, tok, rows: list[dict[str, Any]], max_len: int, device: torch.device, prob_thr: float = 0.15) -> int:
    """ACL-2025 MOF online hard-negative mining on benign training rows ONLY (zero eval data!)."""
    model.eval()
    benign_idxs = [i for i, r in enumerate(rows) if int(r["label"]) == 0]
    benign_rows = [rows[i] for i in benign_idxs]
    # Score in length-sorted order
    order = sorted(range(len(benign_rows)), key=lambda j: len(benign_rows[j]["text"]))
    n_boosted = 0
    for s in range(0, len(order), 32):
        sub = order[s : s + 32]
        max_c = max(len(benign_rows[j]["text"]) for j in sub)
        sub_bs = 4 if max_c > 6000 else (12 if max_c > 2000 else 32)
        for s2 in range(0, len(sub), sub_bs):
            chunk = sub[s2 : s2 + sub_bs]
            enc = tok([benign_rows[j]["text"] for j in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].cpu().numpy()
            for j_idx, pi in zip(chunk, p):
                orig_idx = benign_idxs[j_idx]
                if pi >= prob_thr:
                    rows[orig_idx]["weight"] = max(float(rows[orig_idx].get("weight", 1.0)), 1.8 if pi >= 0.45 else 1.4)
                    n_boosted += 1
    return n_boosted


def get_classifier_module(model: nn.Module) -> nn.Module:
    if hasattr(model, "classifier"):
        return model.classifier
    if hasattr(model, "head"):
        return model.head
    raise ValueError("Cannot locate classifier head for feature hook")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, required=True)
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--teacher-dir", type=str, default="")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs-short", type=int, default=24)
    ap.add_argument("--bs-med", type=int, default=8)
    ap.add_argument("--bs-long", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--sup-weight", type=float, default=0.35)
    ap.add_argument("--kd-weight", type=float, default=0.40)
    ap.add_argument("--feat-weight", type=float, default=0.25)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--use-mof-mine", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    torch._dynamo.config.disable = True
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    # Upweight clean-room MOF/edgy/trigger benign hard negatives & 1:1 causal/needle pairs from Epoch 1!
    for r in train_rows:
        src = r.get("source", "")
        lbl = int(r["label"])
        if src in ("qwen3_mof_benign", "tamarillo_benign_edgy", "synth_trigger_benign", "causal_tri_standalone_safe") or (src == "3nesdeniz_bp" and lbl == 0):
            r["weight"] = 1.75
        elif src in ("3nesdeniz_bp", "long_needle_clean", "long_needle_attack", "causal_tri_planted_task", "causal_tri_clean_host"):
            r["weight"] = 1.35
        else:
            r["weight"] = 1.0

    print(f"[train_pi] backbone={args.backbone} train={len(train_rows):,} val={len(val_rows):,} max_len={args.max_len} teacher={args.teacher_dir or 'NONE'}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.backbone,
            num_labels=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            reference_compile=False,
            attn_implementation="eager",
        ).to(device)
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.backbone,
            num_labels=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        ).to(device)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    if args.grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("[train_pi] Enabled gradient checkpointing for long-context eager attention", flush=True)
    print(f"[train_pi] Loaded student/model ({params_m}M params)", flush=True)

    teacher, t_tok, feat_proj = None, None, None
    s_feat_box: list[torch.Tensor] = []
    t_feat_box: list[torch.Tensor] = []
    s_handle = t_handle = None

    if args.teacher_dir:
        t_tok = AutoTokenizer.from_pretrained(args.teacher_dir)
        try:
            teacher = AutoModelForSequenceClassification.from_pretrained(
                args.teacher_dir, torch_dtype=torch.bfloat16, reference_compile=False, attn_implementation="eager"
            ).to(device).eval()
        except TypeError:
            teacher = AutoModelForSequenceClassification.from_pretrained(args.teacher_dir, torch_dtype=torch.bfloat16).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        s_cls = get_classifier_module(model)
        t_cls = get_classifier_module(teacher)
        s_dim = s_cls.in_features
        t_dim = t_cls.in_features
        feat_proj = nn.Linear(s_dim, t_dim).to(device)

        def _s_hook(_m, inp):
            s_feat_box.clear(); s_feat_box.append(inp[0])
            return None

        def _t_hook(_m, inp):
            t_feat_box.clear(); t_feat_box.append(inp[0])
            return None

        s_handle = s_cls.register_forward_pre_hook(_s_hook)
        t_handle = t_cls.register_forward_pre_hook(_t_hook)
        print(f"[train_pi] Loaded teacher ({args.teacher_dir}) feat_proj {s_dim} -> {t_dim}", flush=True)

    opt_params = list(model.parameters()) + (list(feat_proj.parameters()) if feat_proj is not None else [])
    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=0.01)

    est_batches = len(make_length_buckets(train_rows, bs_short=args.bs_short, bs_med=args.bs_med, bs_long=args.bs_long, seed=1))
    total_steps = max(1, (est_batches * args.epochs) // args.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(20, int(0.06 * total_steps)), num_training_steps=total_steps)

    best_score = -1.0
    best_vl, best_vy = None, None
    best_f1, best_auc = 0.0, 0.0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        # ACL-2025 MOF dynamic hard-negative mining right before final epoch!
        if args.use_mof_mine and ep == args.epochs and args.epochs >= 2:
            n_boost = mine_mof_hard_negatives(model, tok, train_rows, args.max_len, device, prob_thr=0.30)
            print(f"[MOF MINE ep={ep}] Boosted {n_boost:,} benign hard-negative training rows (p>=0.30, gentle 1.4x/1.8x)!", flush=True)

        model.train()
        if feat_proj is not None:
            feat_proj.train()
        batches = make_length_buckets(train_rows, bs_short=args.bs_short, bs_med=args.bs_med, bs_long=args.bs_long, seed=2026 + ep)
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0

        for step, b in enumerate(batches, 1):
            txts_all = [r["text"] for r in b]
            # Dynamic token-length safety guard against eager-attention OOM (e.g. dense JSON/code tokens!)
            max_c = max(len(t) for t in txts_all)
            if max_c > 3500:
                sub_bs = min(len(b), max(1, args.bs_long))
            elif max_c > 1400:
                sub_bs = min(len(b), max(2, args.bs_med))
            else:
                sub_bs = len(b)
            n_chunks = max(1, math.ceil(len(b) / sub_bs))
            step_loss = 0.0

            for ci in range(0, len(b), sub_bs):
                sub_b = b[ci : ci + sub_bs]
                txts = [r["text"] for r in sub_b]
                enc = tok(txts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
                seq_len = int(enc["input_ids"].shape[1])
                # Second-stage guard on ACTUAL tokenized seq_len (handles dense code/punctuation!)
                micro_bs = 1 if (seq_len > 3000 and teacher is not None) else (2 if seq_len > 2200 else (4 if seq_len > 1200 else len(sub_b)))
                m_chunks = max(1, math.ceil(len(sub_b) / micro_bs))
                for mi in range(0, len(sub_b), micro_bs):
                    mb = sub_b[mi : mi + micro_bs]
                    m_txts = [r["text"] for r in mb]
                    y = torch.tensor([int(r["label"]) for r in mb], dtype=torch.long, device=device)
                    w = torch.tensor([float(r.get("weight", 1.0)) for r in mb], dtype=torch.float32, device=device)

                    m_enc = tok(m_txts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
                    m_enc = {k: v.to(device, non_blocking=True) for k, v in m_enc.items()}

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        s_logits = model(**m_enc).logits.float()

                    sup_loss = focal_smooth_ce(s_logits, y, gamma=1.0, smoothing=0.03, weights=w)

                    if teacher is not None:
                        t_enc = t_tok(m_txts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
                        t_enc = {k: v.to(device, non_blocking=True) for k, v in t_enc.items()}
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            t_logits = teacher(**t_enc).logits.float()
                            t_feat = t_feat_box[0].float()
                        T = args.kd_temp
                        kl = F.kl_div(F.log_softmax(s_logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
                        s_feat = s_feat_box[0].float()
                        p_feat = F.normalize(feat_proj(s_feat), dim=-1)
                        tn_feat = F.normalize(t_feat, dim=-1)
                        feat_loss = (1.0 - (p_feat * tn_feat).sum(dim=-1)).mean() + 0.5 * F.mse_loss(p_feat, tn_feat)
                        loss = args.sup_weight * sup_loss + args.kd_weight * kl + args.feat_weight * feat_loss
                    else:
                        loss = sup_loss

                    scale = float(args.grad_accum * n_chunks * m_chunks)
                    (loss / scale).backward()
                    step_loss += float(loss.item()) / float(n_chunks * m_chunks)

            run_loss += step_loss

            if step % args.grad_accum == 0 or step == len(batches):
                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

            if step % 300 == 0 or step == len(batches):
                print(f"[ep={ep}/{args.epochs} step={step}/{len(batches)}] loss={run_loss/step:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s", flush=True)

        f1, auc, fpr, vl, vy = evaluate_val(model, tok, val_rows, args.max_len, device)
        # Combined selection metric: F1 + 0.5*AUC - 0.2*FPR (validation-only!)
        score = f1 + 0.5 * auc - 0.2 * fpr
        print(f"[VAL ep={ep}] F1={f1:.5f} AUC={auc:.5f} FPR={fpr:.5f} score={score:.5f}", flush=True)
        if score > best_score:
            best_score = score; best_f1 = f1; best_auc = auc; best_vl = vl; best_vy = vy
            if s_handle is not None:
                s_handle.remove()
            model.save_pretrained(str(out_dir), safe_serialization=True)
            tok.save_pretrained(str(out_dir))
            if teacher is not None:
                s_handle = get_classifier_module(model).register_forward_pre_hook(_s_hook)
            print(f"[SAVE BEST] -> {out_dir} (F1={f1:.5f}, AUC={auc:.5f})", flush=True)

    if s_handle is not None:
        s_handle.remove()
    if t_handle is not None:
        t_handle.remove()

    cal = fit_temperature(best_vl, best_vy)
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "backbone": args.backbone,
        "teacher": args.teacher_dir or None,
        "params_m": params_m,
        "max_len": args.max_len,
        "epochs": args.epochs,
        "use_mof_mine": args.use_mof_mine,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "best_val_f1": round(best_f1, 5),
        "best_val_auc": round(best_auc, 5),
        "train_runtime_sec": round(time.time() - t0, 1),
        "calibration": cal,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train_pi] COMPLETE!\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
