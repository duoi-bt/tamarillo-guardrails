#!/usr/bin/env python3
"""Train NEW flagship `Tamarillo/prompt-compressor-base` (307.5M `mmBERT-base`) AND
Warm-Start Born-Again 2-Teacher Ensemble KD upgrades for `small` (140.6M) and `tiny-en` (32.0M)!

Root-cause fix over v3.1:
  - Uses the clean `Tamarillo/prompt-compression-corpus-2026` v2 prose/multilingual/math distribution
    (ZERO dilution from 1,298 EN-only v3 prose docs that hurt XQuAD & Long-RAG-2K!)
  - Adds ONLY 45 docs/genre (225 total, ~7%) of exact-label Agent Fact-Survival (`LLMLingua#267`)
    + 2.2x multilingual upsampling + prose-only long stitching up to 2,100 words (`LLMLingua#270`)
  - Stage 1 (`base` 307.5M): Supervised + gentle Reverse-KD anchor (0.30) from live `v2_small` on prose
    so `mmBERT-base` scales past `v2_small` on 5-suite & XQuAD while hitting ~99-100% Agent Fact-Survival!
  - Stage 2 (`small` v3.2 140.6M): Warm-start from live `Tamarillo/prompt-compressor-small` v2 +
    2-Teacher Ensemble KD (`0.55 base + 0.45 live_v2_small` on prose; `1.0 base` on agent).
  - Stage 3 (`tiny-en` v3.2 32.0M): Warm-start from live `Tamarillo/prompt-compressor-tiny-en` v2 +
    2-Teacher Ensemble KD (`0.55 small_v3_2 + 0.45 live_v2_tiny` on prose; `1.0 small_v3_2` on agent).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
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
    eval_val_tok,
    export_onnx_pc,
)
from train_pc_v2 import make_pc_v2_collate
from train_pc_v3 import CRITICAL_FACT_RE
from train_pc_v3_1 import AGENT_DOMAINS, PROPER_NOUN_RE, build_prose_only_stitched_docs


def load_clean_v2_plus_agent_corpus(
    v3_corpus_dir: Path,
    v2_repo: str = "Tamarillo/prompt-compression-corpus-2026",
    agent_per_genre_tr: int = 45,
    agent_per_genre_val: int = 10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    v2_tr_p = Path(hf_hub_download(v2_repo, "data/train-00000-of-00001.parquet", repo_type="dataset"))
    v2_va_p = Path(hf_hub_download(v2_repo, "data/validation-00000-of-00001.parquet", repo_type="dataset"))
    v2_tr = pq.read_table(v2_tr_p).to_pylist()
    v2_va = pq.read_table(v2_va_p).to_pylist()

    v3_tr = pq.read_table(v3_corpus_dir / "train-00000-of-00001.parquet").to_pylist()
    v3_va = pq.read_table(v3_corpus_dir / "validation-00000-of-00001.parquet").to_pylist()

    ag_tr_b: dict[str, list[dict[str, Any]]] = {}
    for r in v3_tr:
        d = str(r.get("domain") or "")
        if d in AGENT_DOMAINS:
            ag_tr_b.setdefault(d, []).append(r)

    ag_va_b: dict[str, list[dict[str, Any]]] = {}
    for r in v3_va:
        d = str(r.get("domain") or "")
        if d in AGENT_DOMAINS:
            ag_va_b.setdefault(d, []).append(r)

    tr_merged = list(v2_tr)
    for d, lst in sorted(ag_tr_b.items()):
        rng.shuffle(lst)
        tr_merged.extend(lst[:agent_per_genre_tr])

    va_merged = list(v2_va)
    for d, lst in sorted(ag_va_b.items()):
        rng.shuffle(lst)
        va_merged.extend(lst[:agent_per_genre_val])

    print(
        f"[corpus_v3_2] v2_tr={len(v2_tr):,} + agent_tr={len(tr_merged)-len(v2_tr)} => {len(tr_merged):,} | "
        f"v2_va={len(v2_va):,} + agent_va={len(va_merged)-len(v2_va)} => {len(va_merged):,}",
        flush=True,
    )
    return tr_merged, va_merged


def filter_and_upsample(
    tr_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    is_multilingual: bool,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    tr_out: list[dict[str, Any]] = []
    for r in tr_rows:
        lg = str(r.get("lang") or "en").lower()
        dom = str(r.get("domain") or "")
        if not is_multilingual and lg not in ("en", "english"):
            continue
        tr_out.append(r)
        if is_multilingual and dom not in AGENT_DOMAINS and lg not in ("en", "english"):
            tr_out.append(dict(r))
            if rng.random() < 0.25:
                tr_out.append(dict(r))

    val_out = [
        r for r in val_rows
        if is_multilingual or str(r.get("lang") or "en").lower() in ("en", "english")
    ]
    rng.shuffle(tr_out)
    print(
        f"[split multi={is_multilingual}] tr={len(tr_out):,} va={len(val_out):,} | "
        f"agent_tr={sum(1 for r in tr_out if r.get('domain') in AGENT_DOMAINS)} | "
        f"non_en_tr={sum(1 for r in tr_out if str(r.get('lang','en')).lower() not in ('en','english'))}",
        flush=True,
    )
    return tr_out, val_out


def encode_docs_v3_2(rows: list[dict[str, Any]], tokenizer: Any, max_length: int = 3584) -> list[dict[str, Any]]:
    encoded = []
    for r in rows:
        words = r["words"]
        labels = r["labels"]
        if not words or len(words) != len(labels):
            continue
        is_agent = str(r.get("domain") or "") in AGENT_DOMAINS
        text = " ".join(words)
        w_spans, w_wt = [], []
        pos = 0
        for wi_idx, w in enumerate(words):
            w_spans.append((pos, pos + len(w)))
            wt = 1.0
            if CRITICAL_FACT_RE.search(w):
                wt = 1.45
            elif (not is_agent) and wi_idx > 0 and PROPER_NOUN_RE.match(w) and not words[wi_idx - 1].endswith((".", "!", "?", ":")):
                wt = 1.15
            w_wt.append(wt)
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
        wi, nw = 0, len(w_spans)
        for ti, (cs, ce) in enumerate(offsets):
            if ce <= cs:
                continue
            while wi < nw and w_spans[wi][1] <= cs:
                wi += 1
            if wi < nw and w_spans[wi][0] < ce:
                lb = int(labels[wi])
                tok_labels[ti] = lb
                if lb == 1:
                    tok_weights[ti] = w_wt[wi]
        if any(x != -100 for x in tok_labels):
            encoded.append({
                "input_ids": np.asarray(ids, dtype=np.int32),
                "labels": np.asarray(tok_labels, dtype=np.int8),
                "weights": np.asarray(tok_weights, dtype=np.float16),
                "length": len(ids),
                "is_agent": is_agent,
                "text": text,
                "offsets": offsets,
            })
    return encoded


@torch.no_grad()
def project_teacher_logits(
    encoded: list[dict[str, Any]],
    teacher_ref: str,
    device: str,
    use_bf16: bool,
    max_length: int = 3584,
    batch_size: int = 16,
) -> list[np.ndarray]:
    t_tok = AutoTokenizer.from_pretrained(teacher_ref, use_fast=True)
    t_cfg = AutoConfig.from_pretrained(teacher_ref)
    if hasattr(t_cfg, "reference_compile"):
        t_cfg.reference_compile = False
    teacher = AutoModelForTokenClassification.from_pretrained(
        teacher_ref, config=t_cfg, attn_implementation="eager"
    ).to(device).eval()

    dtype = torch.bfloat16 if use_bf16 else torch.float16
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]["text"]), reverse=True)
    out: list[np.ndarray | None] = [None] * len(encoded)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        texts = [encoded[i]["text"] for i in idxs]
        t_enc = t_tok(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        t_offsets = t_enc.pop("offset_mapping").tolist()
        tin = {k: v.to(device) for k, v in t_enc.items()}
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = teacher(**tin).logits.float()
        z_keep = (logits[:, :, 1] - logits[:, :, 0]).clamp(-10.0, 10.0).cpu().numpy()

        for j, k in enumerate(idxs):
            t_spans = [(int(cs), int(ce), float(z_keep[j, t])) for t, (cs, ce) in enumerate(t_offsets[j]) if ce > cs]
            s_offsets = encoded[k]["offsets"]
            t_z = np.full(len(s_offsets), -999.0, dtype=np.float32)
            ptr, nt = 0, len(t_spans)
            for si, (cs, ce) in enumerate(s_offsets):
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
                    t_z[si] = num / den
            out[k] = t_z

    del teacher, t_tok
    gc.collect()
    torch.cuda.empty_cache()
    return [x for x in out if x is not None]


def annotate_ensemble_logits(
    encoded: list[dict[str, Any]],
    teachers: list[tuple[str, float, float]],  # (ref, w_prose, w_agent)
    device: str,
    use_bf16: bool,
    max_length: int = 3584,
) -> None:
    proj_list = [project_teacher_logits(encoded, ref, device, use_bf16, max_length=max_length) for ref, _, _ in teachers]
    for i, item in enumerate(encoded):
        is_ag = bool(item.get("is_agent", False))
        L = len(item["offsets"])
        num = np.zeros(L, dtype=np.float32)
        den = np.zeros(L, dtype=np.float32)
        for (_, wp, wa), proj in zip(teachers, proj_list):
            w = wa if is_ag else wp
            if w <= 0.0:
                continue
            arr = proj[i]
            valid = arr > -500.0
            num[valid] += w * arr[valid]
            den[valid] += w
        comb = np.full(L, -999.0, dtype=np.float16)
        m = den > 0.0
        comb[m] = (num[m] / den[m]).astype(np.float16)
        item["t_logit"] = comb
        item.pop("text", None)
        item.pop("offsets", None)


def compute_pc_loss_weighted(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    device: str,
    kd_alpha: float = 0.50,
) -> torch.Tensor:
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

    sup = l_bce + 0.25 * l_rank

    if "t_logit" in batch and kd_alpha > 0.0:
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
            kd_loss = 0.80 * l_kl + 0.60 * l_zstd.mean()
            return (1.0 - kd_alpha) * sup + kd_alpha * kd_loss
    return sup


def train_stage(
    init_model: str,
    tag_name: str,
    tr_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    out_dir: Path,
    epochs: float,
    lr: float,
    batch_size: int,
    grad_accum: int,
    teachers: list[tuple[str, float, float]] | None = None,
    kd_alpha: float = 0.50,
    warm_start: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(init_model, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    tr_aug = build_prose_only_stitched_docs(tr_rows, max_words=2100, stitch_prob=0.35, seed=seed)
    tr_enc = encode_docs_v3_2(tr_aug, tok, max_length=3584)
    val_enc = encode_docs_v3_2(val_rows, tok, max_length=3584)
    for x in val_enc:
        x.pop("text", None)
        x.pop("offsets", None)

    with_kd = bool(teachers)
    if with_kd and teachers is not None:
        print(f"[{tag_name}] Annotating ensemble logits from {teachers}...", flush=True)
        annotate_ensemble_logits(tr_enc, teachers, device, use_bf16, max_length=3584)
    else:
        for x in tr_enc:
            x.pop("text", None)
            x.pop("offsets", None)

    cfg = AutoConfig.from_pretrained(init_model, num_labels=2, id2label=PC_ID2LABEL, label2id=PC_LABEL2ID)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForTokenClassification.from_pretrained(
        init_model, config=cfg, attn_implementation="eager", ignore_mismatched_sizes=True
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    tr_loader = DataLoader(SimpleDS(tr_enc), batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=make_pc_v2_collate(pad_id, with_kd))
    val_loader = DataLoader(SimpleDS(val_enc), batch_size=16, shuffle=False, num_workers=0, collate_fn=make_pc_v2_collate(pad_id, False))

    total_steps = max(1, int(math.ceil(len(tr_loader) / grad_accum * epochs)))
    warmup = max(20, int(0.08 * total_steps))
    eval_every = max(50, total_steps // 6)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    ema = ModelEMA(model, decay=0.995)

    t0 = time.time()
    best_score, best_m, hist = -1.0, {}, []
    if warm_start:
        vm0 = eval_val_tok(model, val_loader, device, use_bf16)
        vm0["step"] = 0
        vm0["weights"] = "init"
        hist.append(vm0)
        print(f"[{tag_name} 0/{total_steps} init] {vm0}", flush=True)
        best_score = vm0["selection_score"]
        best_m = dict(vm0)
        model.save_pretrained(str(out_dir), safe_serialization=True)
        tok.save_pretrained(str(out_dir))

    gstep, acc = 0, 0
    opt.zero_grad(set_to_none=True)
    model.train()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    for _ep in range(int(math.ceil(epochs))):
        for si, batch in enumerate(tr_loader):
            if gstep >= total_steps:
                break
            seq_l = batch["input_ids"].shape[1]
            sub_bs = max(2, batch_size // 4) if seq_l > 1600 else (max(4, batch_size // 2) if seq_l > 800 else batch_size)
            bs_a = batch["input_ids"].shape[0]
            sbs = [batch] if bs_a <= sub_bs else [{k: v[j : j + sub_bs] for k, v in batch.items()} for j in range(0, bs_a, sub_bs)]
            for sb in sbs:
                tin = {"input_ids": sb["input_ids"].to(device), "attention_mask": sb["attention_mask"].to(device)}
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(**tin).logits
                loss = compute_pc_loss_weighted(logits, sb, device, kd_alpha=kd_alpha) / (grad_accum * len(sbs))
                loss.backward()
            acc += 1
            if acc == grad_accum or (si + 1 == len(tr_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
                acc = 0
                gstep += 1
                if gstep % eval_every == 0 or gstep == total_steps:
                    for tag, swap in (("raw", False), ("ema", True)):
                        bak = ema.swap_in(model) if swap else None
                        vm = eval_val_tok(model, val_loader, device, use_bf16)
                        vm["step"] = gstep
                        vm["weights"] = tag
                        hist.append(vm)
                        print(f"[{tag_name} {gstep}/{total_steps} {tag}] {vm}", flush=True)
                        if vm["selection_score"] > best_score:
                            best_score = vm["selection_score"]
                            best_m = dict(vm)
                            model.save_pretrained(str(out_dir), safe_serialization=True)
                            tok.save_pretrained(str(out_dir))
                        if bak is not None:
                            ema.restore(model, bak)

    summary = {
        "init_model": init_model,
        "warm_start": warm_start,
        "teachers": teachers,
        "kd_alpha": kd_alpha,
        "train_docs_raw": len(tr_rows),
        "train_docs_stitched": len(tr_enc),
        "val_docs": len(val_enc),
        "train_runtime_sec": round(time.time() - t0, 1),
        "best_val_metrics": best_m,
        "val_history": hist,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-corpus-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tr_all, va_all = load_clean_v2_plus_agent_corpus(Path(args.v3_corpus_dir), seed=42)
    tr_multi, va_multi = filter_and_upsample(tr_all, va_all, is_multilingual=True, seed=42)
    tr_en, va_en = filter_and_upsample(tr_all, va_all, is_multilingual=False, seed=42)

    # 1. NEW Flagship `Tamarillo/prompt-compressor-base` (307.5M mmBERT-base)
    # Reverse-KD anchor (kd_alpha=0.30) from live v2_small on prose/multilingual only; pure exact labels on agent!
    base_dir = out_root / "prompt-compressor-base"
    train_stage(
        "jhu-clsp/mmBERT-base",
        "base-307m",
        tr_multi,
        va_multi,
        base_dir,
        epochs=3.5,
        lr=2.5e-5,
        batch_size=16,
        grad_accum=2,
        teachers=[("Tamarillo/prompt-compressor-small", 1.0, 0.0)],
        kd_alpha=0.30,
        warm_start=False,
        seed=42,
    )
    export_onnx_pc(base_dir, threads=4)

    # 2. Warm-Start Born-Again 2-Teacher Ensemble KD `Tamarillo/prompt-compressor-small` v3.2 (140.6M)
    small_dir = out_root / "prompt-compressor-small"
    train_stage(
        "Tamarillo/prompt-compressor-small",
        "small-v3.2",
        tr_multi,
        va_multi,
        small_dir,
        epochs=2.0,
        lr=1.8e-5,
        batch_size=16,
        grad_accum=2,
        teachers=[(str(base_dir), 0.55, 1.0), ("Tamarillo/prompt-compressor-small", 0.45, 0.0)],
        kd_alpha=0.50,
        warm_start=True,
        seed=42,
    )
    export_onnx_pc(small_dir, threads=4)

    # 3. Warm-Start Born-Again 2-Teacher Ensemble KD `Tamarillo/prompt-compressor-tiny-en` v3.2 (32.0M)
    tiny_dir = out_root / "prompt-compressor-tiny-en"
    train_stage(
        "Tamarillo/prompt-compressor-tiny-en",
        "tiny-v3.2",
        tr_en,
        va_en,
        tiny_dir,
        epochs=2.5,
        lr=3.5e-5,
        batch_size=16,
        grad_accum=2,
        teachers=[(str(small_dir), 0.55, 1.0), ("Tamarillo/prompt-compressor-tiny-en", 0.45, 0.0)],
        kd_alpha=0.50,
        warm_start=True,
        seed=42,
    )
    export_onnx_pc(tiny_dir, threads=4)
    print("[pc_v3_2] ALL 3 TIERS (base 307M + small v3.2 + tiny-en v3.2) TRAINED & ONNX EXPORTED!", flush=True)


if __name__ == "__main__":
    main()
