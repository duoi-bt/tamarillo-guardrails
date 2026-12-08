"""Train Tamarillo/phishing-guard (Family #15):
  - Internal teacher: jhu-clsp/mmBERT-base (307.5M, NOT shipped)
  - Distilled students via Penultimate Feature-KD + Logit-KD (MLP projector discarded at inference):
      * Tamarillo/phishing-guard-tiny-en (32.0M jhu-clsp/ettin-encoder-32m, EN, 8K native RoPE)
      * Tamarillo/phishing-guard-small   (140.6M jhu-clsp/mmBERT-small, Multilingual 10 langs, 8K native RoPE)
  - Exact 1-line binary drop-in schema: id2label = {0: "benign", 1: "phishing"}.
  - Per-modality calibration (`overall`, `email`, `url`, `agent_tool_output`) saved in `calibration.json`!
"""

from __future__ import annotations

import argparse
import copy
import json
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

ID2LABEL = {0: "benign", 1: "phishing"}
LABEL2ID = {"benign": 0, "phishing": 1}


class TextClsDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class WeightedLengthBucketSampler:
    """Weighted sampling + length-bucketed micro-batching with token budget cap.
    Prevents mixing 15-token URLs with 1,536-token emails in the same batch (3-5x faster & NaN/OOM-proof).
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        batch_size: int,
        max_tokens: int = 8192,
        seed: int = 2026,
        weighted: bool = True,
    ) -> None:
        self.rows = rows
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.seed = seed
        self.weighted = weighted
        self.epoch = 0
        self.approx_toks = [min(1536, max(16, len(str(r["text"])) // 3 + 12)) for r in rows]
        self.weights = np.array([float(r.get("weight", 1.0)) for r in rows], dtype=np.float64)
        self.probs = self.weights / self.weights.sum()
        self._batches = self._build_batches(0)

    def _build_batches(self, ep: int) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + ep * 997)
        n = len(self.rows)
        if self.weighted:
            idxs = rng.choice(n, size=n, replace=True, p=self.probs).tolist()
        else:
            idxs = list(range(n))
        # Sort by approximate token length (with small jitter on train) so each batch has tight length spread
        if self.weighted:
            idxs.sort(key=lambda i: self.approx_toks[i] + int(rng.integers(-8, 9)))
        else:
            idxs.sort(key=lambda i: self.approx_toks[i])
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for idx in idxs:
            t = self.approx_toks[idx]
            new_max = max(cur_max, t)
            if cur and (len(cur) >= self.batch_size or new_max * (len(cur) + 1) > self.max_tokens):
                batches.append(cur)
                cur = [idx]
                cur_max = t
            else:
                cur.append(idx)
                cur_max = new_max
        if cur:
            batches.append(cur)
        if self.weighted:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        self._batches = self._build_batches(self.epoch)
        self.epoch += 1
        for b in self._batches:
            yield b

    def __len__(self) -> int:
        return len(self._batches)


class FocalSmoothCE(nn.Module):
    def __init__(self, gamma: float = 1.0, smoothing: float = 0.03) -> None:
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        n_cls = logits.size(-1)
        with torch.no_grad():
            smooth_t = torch.full_like(log_p, self.smoothing / (n_cls - 1))
            smooth_t.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        pt = p.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        ce = -(smooth_t * log_p).sum(dim=-1)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


@torch.no_grad()
def eval_val(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, list[str]]:
    model.eval()
    all_logits, all_y, all_mods = [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(input_ids=ids, attention_mask=mask).logits.float()
        all_logits.append(z.cpu().numpy())
        all_y.append(batch["labels"].numpy())
        all_mods.extend(batch["modalities"])
    logits = np.concatenate(all_logits, axis=0)
    y = np.concatenate(all_y, axis=0)
    ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p1 = (ex / ex.sum(axis=-1, keepdims=True))[:, 1]
    preds = (p1 >= 0.50).astype(np.int32)
    auc = float(roc_auc_score(y, p1))
    f1 = float(f1_score(y, preds))
    neg = y == 0
    fpr = float((preds[neg] == 1).mean()) if neg.any() else 0.0
    return {"roc_auc": round(auc, 5), "f1": round(f1, 5), "fpr": round(fpr, 5)}, logits, y, all_mods


def fit_per_modality_calibration(logits: np.ndarray, y: np.ndarray, modalities: list[str]) -> dict[str, Any]:
    t_logits = torch.tensor(logits, dtype=torch.float32)
    t_y = torch.tensor(y, dtype=torch.long)

    def nll(temp: float) -> float:
        return float(F.cross_entropy(t_logits / temp, t_y).item())

    T = float(minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded").x)
    probs = torch.softmax(t_logits / T, dim=-1).numpy()[:, 1]

    def _best_thr(y_sub: np.ndarray, p_sub: np.ndarray) -> dict[str, Any]:
        best_f1, best_t = -1.0, 0.50
        for t in np.linspace(0.15, 0.85, 71):
            f = float(f1_score(y_sub, (p_sub >= t).astype(np.int32), zero_division=0))
            if f > best_f1:
                best_f1, best_t = f, float(t)
        neg = y_sub == 0
        fpr05 = float((p_sub[neg] >= 0.50).mean()) if neg.any() else 0.0
        return {
            "n": int(len(y_sub)),
            "val_auc": round(float(roc_auc_score(y_sub, p_sub)), 5) if len(set(y_sub.tolist())) == 2 else 0.0,
            "val_f1_050": round(float(f1_score(y_sub, (p_sub >= 0.50).astype(np.int32), zero_division=0)), 5),
            "val_fpr_050": round(fpr05, 5),
            "val_opt_thr": round(best_t, 3),
            "val_opt_f1": round(best_f1, 5),
        }

    per_mod: dict[str, Any] = {"overall": _best_thr(y, probs)}
    mods_arr = np.array(modalities)
    for m in ("email", "url", "agent_tool_output"):
        mask = mods_arr == m
        if int(mask.sum()) >= 20 and len(set(y[mask].tolist())) == 2:
            per_mod[m] = _best_thr(y[mask], probs[mask])

    return {
        "temperature": round(T, 4),
        "id2label": ID2LABEL,
        "by_modality": per_mod,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, required=True)
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--val-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--teacher-dir", type=str, default="")
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--sup-weight", type=float, default=0.40)
    ap.add_argument("--kd-weight", type=float, default=0.35)
    ap.add_argument("--feat-weight", type=float, default=0.25)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--attn-impl", type=str, default="sdpa")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    with Path(args.train_jsonl).open(encoding="utf-8") as fh:
        train_rows = [json.loads(l) for l in fh if l.strip()]
    for idx, r in enumerate(train_rows):
        r["_row_id"] = idx
    with Path(args.val_jsonl).open(encoding="utf-8") as fh:
        val_rows = [json.loads(l) for l in fh if l.strip()]

    tok = AutoTokenizer.from_pretrained(args.backbone)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.backbone,
            num_labels=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            attn_implementation=args.attn_impl,
            reference_compile=False,
            ignore_mismatched_sizes=True,
        ).to(device)
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.backbone,
            num_labels=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            attn_implementation=args.attn_impl,
            ignore_mismatched_sizes=True,
        ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    t_logits_all: torch.Tensor | None = None
    t_feats_all: torch.Tensor | None = None
    feat_proj: nn.Module | None = None
    if args.teacher_dir:
        print(f"[fkd] Pre-computing frozen bf16 teacher logits + penultimate features from {args.teacher_dir}...", flush=True)
        t_tok = AutoTokenizer.from_pretrained(args.teacher_dir)
        try:
            teacher = AutoModelForSequenceClassification.from_pretrained(
                args.teacher_dir,
                attn_implementation=args.attn_impl,
                reference_compile=False,
                torch_dtype=torch.bfloat16,
            ).to(device).eval()
        except TypeError:
            teacher = AutoModelForSequenceClassification.from_pretrained(
                args.teacher_dir,
                attn_implementation=args.attn_impl,
                torch_dtype=torch.bfloat16,
            ).to(device).eval()
        s_dim = int(model.classifier.in_features)
        t_dim = int(teacher.classifier.in_features)
        t_box: list[torch.Tensor] = []

        def _t_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            t_box.clear()
            t_box.append(inp[0])
            return None

        th = teacher.classifier.register_forward_pre_hook(_t_hook)
        t_logits_all = torch.zeros((len(train_rows), 2), dtype=torch.float32)
        t_feats_all = torch.zeros((len(train_rows), t_dim), dtype=torch.float16)
        t_sampler = WeightedLengthBucketSampler(train_rows, batch_size=32, max_tokens=12288, seed=args.seed, weighted=False)
        t_start = time.time()
        with torch.no_grad():
            for b_idxs in t_sampler:
                texts = [str(train_rows[i]["text"]) for i in b_idxs]
                t_enc = t_tok(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
                tids = t_enc["input_ids"].to(device, non_blocking=True)
                tmask = t_enc["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    tl = teacher(input_ids=tids, attention_mask=tmask).logits.float()
                tf = t_box[0].to(torch.float16).cpu()
                tl_cpu = tl.cpu()
                for k, row_i in enumerate(b_idxs):
                    t_logits_all[row_i] = tl_cpu[k]
                    t_feats_all[row_i] = tf[k]
        th.remove()
        del teacher
        torch.cuda.empty_cache()
        feat_proj = nn.Sequential(nn.Linear(s_dim, t_dim), nn.GELU(), nn.Linear(t_dim, t_dim)).to(device)
        print(
            f"[fkd] Cached teacher outputs for {len(train_rows):,} rows in {(time.time()-t_start)/60:.1f}m | "
            f"s_dim={s_dim} -> t_dim={t_dim}",
            flush=True,
        )

    print(
        f"[train-phish] {args.backbone} ({n_params:.2f}M) | max_len={args.max_length} | "
        f"train={len(train_rows):,}, val={len(val_rows):,} | kd={t_logits_all is not None}",
        flush=True,
    )

    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [str(r["text"]) for r in batch]
        labels = torch.tensor([int(r["label"]) for r in batch], dtype=torch.long)
        mods = [str(r.get("modality", "email")) for r in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        out: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "modalities": mods,
        }
        if t_logits_all is not None and t_feats_all is not None:
            rids = [int(r["_row_id"]) for r in batch]
            out["t_logits"] = t_logits_all[rids]
            out["t_feats"] = t_feats_all[rids]
        return out

    def _val_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [str(r["text"]) for r in batch]
        labels = torch.tensor([int(r["label"]) for r in batch], dtype=torch.long)
        mods = [str(r.get("modality", "email")) for r in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels, "modalities": mods}

    train_sampler = WeightedLengthBucketSampler(train_rows, batch_size=args.batch_size, max_tokens=8192, seed=args.seed, weighted=True)
    val_sampler = WeightedLengthBucketSampler(val_rows, batch_size=args.batch_size * 2, max_tokens=12288, seed=args.seed, weighted=False)
    train_loader = DataLoader(TextClsDataset(train_rows), batch_sampler=train_sampler, num_workers=0, collate_fn=_collate, pin_memory=True)
    val_loader = DataLoader(TextClsDataset(val_rows), batch_sampler=val_sampler, num_workers=0, collate_fn=_val_collate, pin_memory=True)

    head_p, body_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ("classifier", "head")):
            head_p.append(p)
        else:
            body_p.append(p)
    pgs = [
        {"params": body_p, "lr": args.lr, "weight_decay": 0.01},
        {"params": head_p + (list(feat_proj.parameters()) if feat_proj is not None else []), "lr": args.lr * 4.0, "weight_decay": 0.01},
    ]
    opt = torch.optim.AdamW(pgs)
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(20, int(0.08 * total_steps)), num_training_steps=total_steps)
    criterion = FocalSmoothCE(gamma=1.0, smoothing=0.03)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.996
    if args.grad_ckpt:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            print("[train-phish] Enabled gradient checkpointing on student/teacher train model (use_reentrant=False)", flush=True)
        except Exception as e:
            print(f"[train-phish] Gradient checkpointing skipped: {e}", flush=True)

    s_box: list[torch.Tensor] = []
    handles = []
    if t_logits_all is not None:
        def _s_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            s_box.clear()
            s_box.append(inp[0])
            return None

        handles.append(model.classifier.register_forward_pre_hook(_s_hook))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_state = None
    best_logits, best_y, best_mods = None, None, None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        if feat_proj is not None:
            feat_proj.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits.float()
            sup_loss = criterion(logits, y)

            if t_logits_all is not None and feat_proj is not None:
                s_feat = s_box[0].float()
                t_logits = batch["t_logits"].to(device, non_blocking=True)
                t_feat = batch["t_feats"].to(device, non_blocking=True).float()
                T = args.kd_temp
                kl = F.kl_div(F.log_softmax(logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
                s_std = (logits - logits.mean(dim=0, keepdim=True)) / (logits.std(dim=0, keepdim=True) + 1e-4)
                t_std = (t_logits - t_logits.mean(dim=0, keepdim=True)) / (t_logits.std(dim=0, keepdim=True) + 1e-4)
                kd_loss = 0.70 * kl + 0.30 * F.mse_loss(s_std, t_std)
                sp = F.normalize(feat_proj(s_feat), dim=-1)
                tn = F.normalize(t_feat, dim=-1)
                feat_loss = (1.0 - (sp * tn).sum(dim=-1)).mean() + 0.5 * F.mse_loss(sp, tn)
                loss = (args.sup_weight * sup_loss + args.kd_weight * kd_loss + args.feat_weight * feat_loss) / args.grad_accum
            else:
                loss = sup_loss / args.grad_accum

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                all_p = list(model.parameters()) + (list(feat_proj.parameters()) if feat_proj is not None else [])
                grad_norm = torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                if torch.isfinite(grad_norm):
                    opt.step()
                    sched.step()
                    with torch.no_grad():
                        for pe, pm in zip(ema_model.parameters(), model.parameters()):
                            pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)
                opt.zero_grad(set_to_none=True)
            if step % 600 == 0:
                print(f"    [ep {ep} step {step}/{len(train_loader)}] loss={run_loss/step:.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

        m_raw, lg_raw, y_raw, md_raw = eval_val(model, val_loader, device)
        m_ema, lg_ema, y_ema, md_ema = eval_val(ema_model, val_loader, device)
        sc_raw = 0.5 * m_raw["roc_auc"] + 0.5 * m_raw["f1"]
        sc_ema = 0.5 * m_ema["roc_auc"] + 0.5 * m_ema["f1"]
        pick_ema = sc_ema >= sc_raw
        cur_sc = sc_ema if pick_ema else sc_raw
        cur_m = m_ema if pick_ema else m_raw
        print(
            f"  [ep {ep}/{args.epochs}] loss={run_loss/len(train_loader):.4f} | "
            f"raw={m_raw} | ema={m_ema} | elapsed={(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        if cur_sc > best_score:
            best_score = cur_sc
            src_m = ema_model if pick_ema else model
            best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
            best_logits, best_y, best_mods = (lg_ema, y_ema, md_ema) if pick_ema else (lg_raw, y_raw, md_raw)

    for h in handles:
        h.remove()
    assert best_state is not None
    model.load_state_dict(best_state)
    model.cpu().eval()
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    cal = fit_per_modality_calibration(best_logits, best_y, best_mods)
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "backbone": args.backbone,
        "teacher_dir": args.teacher_dir or None,
        "params_m": round(n_params, 2),
        "max_length": args.max_length,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "epochs": args.epochs,
        "val_overall": cal["by_modality"]["overall"],
        "train_minutes": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_dir} | val_overall={cal['by_modality']['overall']} | T={cal['temperature']}", flush=True)


if __name__ == "__main__":
    main()
