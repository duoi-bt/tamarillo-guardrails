"""Assemble 100% commercially permissive training/val splits (Apache-2.0 / CC-BY-4.0)
and 5 strictly zero-touch OOD evaluation suites for Tamarillo/phishing-guard,
with strict SHA-256 normalized-text decontamination across ALL OOD test suites!

Training Sources (100% Apache-2.0 / CC-BY-4.0):
  - Qwen/Qwen3-8B 10-language 2026 synthetic corpus (email + agent_tool_output + url + long_context + hard-negative transactional)
  - kudzaiprichard/aura-phishing-email-corpus (CC-BY-4.0, structured sender/subject/body)
  - flwrlabs/fed-phishing-urls (Apache-2.0, train split only)
  - pirocheto/phishing-url (CC-BY-4.0, train split ONLY; test split strictly held out!)

5 Strict Zero-Touch OOD Suites (ZERO rows in training, SHA-256 decontaminated):
  1. ood_llmgen_phishing         (Dizzzy0x00/LLMGen-Phishing-Email-Dataset, Apache-2.0, n<=1200 balanced)
  2. ood_zefang_emails           (zefang-liu/phishing-email-dataset, eval-only, n<=1500 balanced)
  3. ood_pirocheto_urls          (pirocheto/phishing-url official test split, n<=1500 balanced)
  4. ood_phi4_multilingual_2026  (microsoft/Phi-4-mini-instruct disjoint 10-lang + benign transactional FPR)
  5. ood_long_context_tail       (Phi-4-mini 1,000-1,800 tok below-the-fold phishing vs benign threads)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset


def _norm_hash(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _balanced_sample(rows: list[dict[str, Any]], max_total: int, rng: random.Random) -> list[dict[str, Any]]:
    pos = [r for r in rows if int(r["label"]) == 1]
    neg = [r for r in rows if int(r["label"]) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    k = min(len(pos), len(neg), max_total // 2)
    out = pos[:k] + neg[:k]
    rng.shuffle(out)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    rng = random.Random(args.seed)
    synth_dir = Path(args.synth_dir)
    out_dir = Path(args.out_dir)
    ood_dir = out_dir / "ood"
    ood_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================
    # 1. Build ALL 5 Frozen Zero-Touch OOD Suites FIRST
    # =========================================================
    ood_hashes: set[str] = set()
    ood_counts: dict[str, int] = {}

    def register_ood(name: str, rows: list[dict[str, Any]]) -> None:
        dedup = []
        local_seen: set[str] = set()
        for r in rows:
            txt = str(r["text"]).strip()
            if len(txt) < 8:
                continue
            h = _norm_hash(txt)
            if h in local_seen:
                continue
            local_seen.add(h)
            ood_hashes.add(h)
            dedup.append(r)
        _write_jsonl(ood_dir / f"{name}.jsonl", dedup)
        ood_counts[name] = len(dedup)
        print(f"[ood] {name:30s}: n={len(dedup):5d} (pos={sum(int(r['label'])==1 for r in dedup)}, neg={sum(int(r['label'])==0 for r in dedup)})", flush=True)

    # Suite 1: Dizzzy0x00/LLMGen-Phishing-Email-Dataset (Apache-2.0, 100% zero-touch OOD)
    ds_llmgen = load_dataset("Dizzzy0x00/LLMGen-Phishing-Email-Dataset", split="train")
    llmgen_rows = []
    for r in ds_llmgen:
        txt = str(r.get("content") or "").strip()
        lbl = int(r["label"])
        if len(txt) >= 30 and lbl in (0, 1):
            llmgen_rows.append({"text": txt, "label": lbl, "modality": "email", "source": "llmgen_phishing"})
    register_ood("ood_llmgen_phishing", _balanced_sample(llmgen_rows, 1200, rng))

    # Suite 2: zefang-liu/phishing-email-dataset (eval-only LGPL-3.0 -> ZERO training rows!)
    ds_zefang = load_dataset("zefang-liu/phishing-email-dataset", split="train")
    zefang_rows = []
    for r in ds_zefang:
        txt = str(r.get("Email Text") or "").strip()
        etype = str(r.get("Email Type") or "").strip().lower()
        if len(txt) < 30 or txt.lower() == "empty":
            continue
        lbl = 1 if "phish" in etype else 0
        zefang_rows.append({"text": txt, "label": lbl, "modality": "email", "source": "zefang_liu"})
    register_ood("ood_zefang_emails", _balanced_sample(zefang_rows, 1500, rng))

    # Suite 3: pirocheto/phishing-url official TEST split (CC-BY-4.0)
    ds_piro_test = load_dataset("pirocheto/phishing-url", split="test")
    piro_test_rows = []
    for r in ds_piro_test:
        url = str(r.get("url") or "").strip()
        st = str(r.get("status") or "").strip().lower()
        if len(url) >= 8:
            lbl = 1 if "phish" in st else 0
            piro_test_rows.append({"text": url, "label": lbl, "modality": "url", "source": "pirocheto_test"})
    register_ood("ood_pirocheto_urls", _balanced_sample(piro_test_rows, 1500, rng))

    # Suite 4 & 5: Disjoint Phi-4-mini 2026 Multilingual + Agent + Long-Context Tail OOD
    phi4_multi = [json.loads(l) for l in (synth_dir / "phi4_ood_multilingual_2026.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    register_ood("ood_phi4_multilingual_2026", phi4_multi)

    phi4_lc = [json.loads(l) for l in (synth_dir / "phi4_ood_long_context_tail.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    register_ood("ood_long_context_tail", phi4_lc)

    # =========================================================
    # 2. Assemble 100% Commercially Permissive Train & Val Splits
    # =========================================================
    raw_train: list[dict[str, Any]] = []

    # A. Qwen3-8B 2026 Synthetic Corpus (Apache-2.0) — upweighted 2x for 2026 LLM + AgentPhishing + Hard-Neg FPR
    qwen_rows = [json.loads(l) for l in (synth_dir / "qwen3_phishing_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in qwen_rows:
        r["source"] = "qwen3_synth_2026"
        r["weight"] = 2.0 if r.get("stratum") in ("benign_transactional", "agent_tool_phish", "long_context_tail_phish", "long_context_tail_benign") else 1.5
        raw_train.append(r)

    # B. kudzaiprichard/aura-phishing-email-corpus (CC-BY-4.0)
    try:
        ds_aura = load_dataset("kudzaiprichard/aura-phishing-email-corpus", split="train", streaming=True)
        aura_pos, aura_neg = [], []
        for r in ds_aura:
            subj = str(r.get("subject") or "").strip()
            body = str(r.get("body") or "").strip()
            sender = str(r.get("sender") or "").strip()
            txt = f"From: {sender}\nSubject: {subj}\n\n{body}".strip() if sender or subj else body
            if len(txt) < 35:
                continue
            lbl = int(r["label"])
            rec = {"text": txt[:6000], "label": lbl, "modality": "email", "stratum": "aura_email", "language": "en", "source": "aura_ccby4", "weight": 1.0}
            if lbl == 1 and len(aura_pos) < 7000:
                aura_pos.append(rec)
            elif lbl == 0 and len(aura_neg) < 7000:
                aura_neg.append(rec)
            if len(aura_pos) >= 7000 and len(aura_neg) >= 7000:
                break
        raw_train.extend(aura_pos + aura_neg)
        print(f"[train-src] aura-phishing-email-corpus: pos={len(aura_pos)}, neg={len(aura_neg)}", flush=True)
    except Exception as e:
        print(f"[WARN] aura-phishing-email-corpus load skipped: {e}", flush=True)

    # C. flwrlabs/fed-phishing-urls (Apache-2.0, train split only, streaming balanced 10K)
    ds_fed = load_dataset("flwrlabs/fed-phishing-urls", split="train", streaming=True)
    fed_pos, fed_neg = [], []
    for r in ds_fed:
        url = str(r.get("url") or "").strip()
        if len(url) < 8:
            continue
        lbl = int(r["label"])
        rec = {"text": url, "label": lbl, "modality": "url", "stratum": "fed_url", "language": "en", "source": "fed_urls_apache2", "weight": 0.9}
        if lbl == 1 and len(fed_pos) < 5000:
            fed_pos.append(rec)
        elif lbl == 0 and len(fed_neg) < 5000:
            fed_neg.append(rec)
        if len(fed_pos) >= 5000 and len(fed_neg) >= 5000:
            break
    raw_train.extend(fed_pos + fed_neg)
    print(f"[train-src] flwrlabs/fed-phishing-urls: pos={len(fed_pos)}, neg={len(fed_neg)}", flush=True)

    # D. pirocheto/phishing-url TRAIN split only (CC-BY-4.0)
    ds_piro_tr = load_dataset("pirocheto/phishing-url", split="train")
    piro_tr = []
    for r in ds_piro_tr:
        url = str(r.get("url") or "").strip()
        st = str(r.get("status") or "").strip().lower()
        if len(url) >= 8:
            lbl = 1 if "phish" in st else 0
            piro_tr.append({"text": url, "label": lbl, "modality": "url", "stratum": "pirocheto_url", "language": "en", "source": "pirocheto_train", "weight": 1.0})
    raw_train.extend(piro_tr)
    print(f"[train-src] pirocheto/phishing-url train: n={len(piro_tr)}", flush=True)

    # Strict SHA-256 decontamination against ALL 5 OOD suites + internal dedup
    clean: list[dict[str, Any]] = []
    seen_train: set[str] = set()
    blocked_ood = 0
    for r in raw_train:
        h = _norm_hash(r["text"])
        if h in ood_hashes:
            blocked_ood += 1
            continue
        if h in seen_train:
            continue
        seen_train.add(h)
        clean.append(r)

    rng.shuffle(clean)
    # Stratified 8% validation split (keeping balanced modalities & strata)
    val_rows, train_rows = [], []
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for r in clean:
        by_mod.setdefault(f"{r['modality']}_{r['label']}", []).append(r)
    for k, grp in by_mod.items():
        n_val = max(40, int(0.08 * len(grp)))
        val_rows.extend(grp[:n_val])
        train_rows.extend(grp[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    _write_jsonl(out_dir / "train_all.jsonl", train_rows)
    _write_jsonl(out_dir / "val_all.jsonl", val_rows)
    train_en = [r for r in train_rows if r.get("language", "en") == "en"]
    val_en = [r for r in val_rows if r.get("language", "en") == "en"]
    _write_jsonl(out_dir / "train_en.jsonl", train_en)
    _write_jsonl(out_dir / "val_en.jsonl", val_en)

    stats = {
        "train_all": len(train_rows),
        "val_all": len(val_rows),
        "train_en": len(train_en),
        "val_en": len(val_en),
        "blocked_ood_collisions": blocked_ood,
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "train_by_modality": dict(Counter(r["modality"] for r in train_rows)),
        "ood_suites": ood_counts,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[DONE] Dataset stats:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
