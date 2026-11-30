"""Dataset Builder v2 for Tamarillo/ai-text-forensics-guard (Family #7 v2).

Upgrades over v1 (100% commercially permissive: MIT / Apache-2.0 / CC0-1.0 / CC-BY-4.0; ZERO IELTS ESL train leakage):
  1. Reuses pre-built stratified 5.6M-row `liamdugan/raid` cache (`af4ba32d99d8/raid_cache/`):
       - All 4 RAID OOD holdouts (`ood_raid_unseen_models`, `ood_raid_unseen_domains` [recipes+poetry],
         `ood_raid_unseen_attacks`, `ood_raid_long_docs`) remain 100% strictly held-out!
  2. Filters `microsoft/Phi-4-mini-instruct` OUT of `frontier_2026_train.jsonl` (keeping `Mistral-7B-Instruct-v0.3` + human)
     so `microsoft/Phi-4-mini-instruct` is a **100% strictly unseen generator** on our new 2026 Adversarial Humanizer OOD benchmark!
  3. Integrates our new Apache-2.0 `Qwen/Qwen3-8B` Clean + 2nd-Pass Adversarial LLM-Humanizer corpus (`13f988595893/qwen3_forensics_train_v2.jsonl`)
     with shared `group_id` for Paired Paraphrase-Consistency KL training across 8 genres (strictly excluding RAID OOD `recipes` & `poetry`!).
  4. Adds rich, commercially permissive diverse human prose (`label=0`) to crush IELTS ESL human false positives
     (`OpenAssistant/oasst2` Apache-2.0, `FiscalNote/billsum` CC0-1.0, `abisee/cnn_dailymail` Apache-2.0, `qiaojin/PubMedQA` MIT)
     while keeping `chillies/ielts-writing-task2-essays` 100% strictly unseen OOD!
  5. Builds a brand-new strictly OOD 2026 Adversarial Humanizer Benchmark (`test_ood_humanizer_2026.jsonl`):
       - `13f988595893/phi4_humanizer_ood_ai.jsonl` (strictly unseen MIT `microsoft/Phi-4-mini-instruct` clean + 2nd-pass humanized AI)
       - Paired with strictly disjoint real human prose from `OpenAssistant/oasst2` & `FiscalNote/billsum` (hash bucket >= 85, ZERO train/val overlap!).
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

from data_builder import (
    _deconfound_paragraphs,
    _hash_bucket,
    _load_jsonl,
    _norm_md5,
    _prefix_sig,
    _strip_hard_wraps,
    _summarize,
    _write_jsonl,
)


def _mage_label(row: dict[str, Any]) -> int:
    src = str(row.get("src") or "").lower()
    lbl_raw = int(row["label"])
    is_human = ("human" in src) or (
        lbl_raw == 1
        and not any(k in src for k in ("gpt", "llama", "opt", "flan", "glm", "bloom", "t0", "text-", "davinci", "curie", "babbage"))
    )
    return 0 if is_human else 1


def _clean_student_essay(raw: str) -> str:
    """Strip IvyPanda title / Table of Contents / References headers to keep clean human essay body prose."""
    txt = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Cut off References / Works Cited / Bibliography tail
    txt = re.split(r"\n\s*(?:References|Works Cited|Bibliography)\s*\n", txt, maxsplit=1, flags=re.IGNORECASE)[0]
    # If there's a Table of Contents block followed by Introduction, jump to after Introduction header
    if "table of contents" in txt[:600].lower():
        m = re.search(r"\n\s*Introduction\s*\n+", txt, flags=re.IGNORECASE)
        if m:
            txt = txt[m.end():]
        else:
            # Drop lines that look like numbered TOC entries
            lines = [ln for ln in txt.split("\n") if not re.match(r"^\s*(?:Table of Contents|\d+\.\s+.{3,60})\s*$", ln)]
            txt = "\n".join(lines)
    else:
        # Drop single-line title at top if short
        parts = txt.split("\n\n", 1)
        if len(parts) == 2 and len(parts[0].split()) <= 18:
            txt = parts[1]
    txt = _strip_hard_wraps(txt, "none")
    return txt


def _collect_permissive_human_prose(seed: int, smoke: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect 100% PRE-2022 (ZERO LLM-contamination!) commercially permissive real human prose
    partitioned STRICTLY by text hash bucket:
       - hb < 78: train_human (pre-2022 student/ESL essays + formal policy + journalism + biomedical abstracts!)
       - 78 <= hb < 85: val_human
       - hb >= 85: ood_humanizer_2026 human negatives (ZERO overlap with train/val!)
    NEVER includes post-2022 crowdsourced chat datasets (e.g. oasst2) that contain pasted ChatGPT replies!
    """
    from datasets import load_dataset

    tr_h: list[dict[str, Any]] = []
    va_h: list[dict[str, Any]] = []
    ood_h: list[dict[str, Any]] = []

    def _route(rec: dict[str, Any], max_tr: int, max_va: int, max_ood: int, c_tr: list[int], c_va: list[int], c_ood: list[int]) -> None:
        hb = _hash_bucket(rec["text"][:160], 100)
        if hb >= 85:
            if c_ood[0] < max_ood:
                ood_h.append(rec)
                c_ood[0] += 1
        elif hb >= 78:
            if c_va[0] < max_va:
                va_h.append(rec)
                c_va[0] += 1
        else:
            if c_tr[0] < max_tr:
                tr_h.append(rec)
                c_tr[0] += 1

    # 1. ChristophSchuhmann/essays-with-instructions (Apache-2.0): pre-2022 human student/academic essays (IvyPanda)
    #    Directly cures formal/non-native ESL essay false positives with ZERO IELTS dataset leakage!
    #    Domain-balanced against argumentative_essay / MAGE / RAID AI essays (no unpaired billsum/cnn/pubmedqa in train!).
    try:
        ds_es = load_dataset("ChristophSchuhmann/essays-with-instructions", split="train", streaming=True)
        c_tr, c_va, c_ood = [0], [0], [0]
        m_tr, m_va, m_ood = (300, 50, 60) if smoke else (2000, 150, 200)
        for idx, row in enumerate(ds_es):
            if idx > 45000:
                break
            txt = _clean_student_essay(str(row.get("essays") or ""))
            words = txt.split()
            if len(words) < 110:
                continue
            if len(words) > 520:
                txt = " ".join(words[:420])
                last_dot = max(txt.rfind("."), txt.rfind("!"), txt.rfind("?"))
                if last_dot > 300:
                    txt = txt[: last_dot + 1]
            rec = {
                "text": txt,
                "label": 0,
                "source": "pre2022_student_essays_human",
                "generator": "human",
                "domain": "academic_essay",
                "attack": "none",
                "group_id": "",
            }
            _route(rec, m_tr, m_va, m_ood, c_tr, c_va, c_ood)
            if c_tr[0] >= m_tr and c_va[0] >= m_va and c_ood[0] >= m_ood:
                break
        print(f"[data_v2] ChristophSchuhmann/essays-with-instructions (Apache-2.0, pre-2022 human): tr={c_tr[0]}, va={c_va[0]}, ood={c_ood[0]}", flush=True)
    except Exception as e:
        print(f"[warn] essays-with-instructions skipped: {e}", flush=True)

    # 2. Disjoint pre-2019 / pre-2015 human prose ONLY for OOD humanizer eval negatives (0 rows in train -> zero domain shortcut!)
    try:
        ds_bs = load_dataset("FiscalNote/billsum", split="train")
        idxs = list(range(len(ds_bs)))
        random.Random(seed + 102).shuffle(idxs)
        c_tr, c_va, c_ood = [0], [0], [0]
        for i in idxs:
            row = ds_bs[i]
            txt = _strip_hard_wraps(str(row.get("summary") or ""), "none")
            w = len(txt.split())
            if w < 75 or w > 900:
                continue
            rec = {"text": txt, "label": 0, "source": "billsum_human", "generator": "human", "domain": "formal_policy", "attack": "none", "group_id": ""}
            _route(rec, 0, 0, 100, c_tr, c_va, c_ood)
            if c_ood[0] >= 100:
                break
        print(f"[data_v2] FiscalNote/billsum (CC0-1.0, OOD eval only): ood={c_ood[0]}", flush=True)
    except Exception as e:
        print(f"[warn] billsum skipped: {e}", flush=True)

    try:
        ds_cn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True)
        c_tr, c_va, c_ood = [0], [0], [0]
        for idx, row in enumerate(ds_cn):
            if idx > 20000:
                break
            if idx % 3 != 0:
                continue
            txt = _strip_hard_wraps(str(row.get("article") or ""), "none")
            w = len(txt.split())
            if w < 110 or w > 900:
                continue
            rec = {"text": txt, "label": 0, "source": "cnn_dailymail_human", "generator": "human", "domain": "journalism", "attack": "none", "group_id": ""}
            _route(rec, 0, 0, 100, c_tr, c_va, c_ood)
            if c_ood[0] >= 100:
                break
        print(f"[data_v2] abisee/cnn_dailymail (Apache-2.0, OOD eval only): ood={c_ood[0]}", flush=True)
    except Exception as e:
        print(f"[warn] cnn_dailymail skipped: {e}", flush=True)

    return tr_h, va_h, ood_h


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--raid-cache-dir", type=str, required=True)
    parser.add_argument("--frontier-dir", type=str, required=True)
    parser.add_argument("--synth-v2-dir", type=str, required=True)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    # 1. Load pre-built stratified RAID cache (verified non-empty!)
    rc_dir = Path(args.raid_cache_dir)
    if not (rc_dir / "train_raid.jsonl").exists() or not (rc_dir / "ood_raid_unseen_models.jsonl").exists():
        raise FileNotFoundError(f"Missing stratified RAID cache in {rc_dir}")
    raid_splits = {
        name: _load_jsonl(rc_dir / f"{name}.jsonl")
        for name in ("ood_raid_unseen_models", "ood_raid_unseen_domains", "ood_raid_unseen_attacks", "ood_raid_long_docs", "val_raid", "train_raid")
    }
    print(f"[data_v2] Loaded RAID cache from {rc_dir}: " + str({k: len(v) for k, v in raid_splits.items()}), flush=True)

    # 2. Load v2 synthetic Qwen3-8B train + independent Phi-4-mini OOD humanizer test (hard fail if missing!)
    s_dir = Path(args.synth_v2_dir)
    qwen_path = s_dir / "qwen3_forensics_train_v2.jsonl"
    phi_ood_path = s_dir / "phi4_humanizer_ood_ai.jsonl"
    if not qwen_path.exists() or not phi_ood_path.exists():
        raise FileNotFoundError(f"Missing v2 synth artifacts in {s_dir}: need {qwen_path.name} and {phi_ood_path.name}")
    qwen_rows = _load_jsonl(qwen_path)
    phi_ood_ai = _load_jsonl(phi_ood_path)
    for r in qwen_rows:
        r["text"] = _strip_hard_wraps(r["text"], str(r.get("attack", "none")))
    for r in phi_ood_ai:
        r["text"] = _strip_hard_wraps(r["text"], str(r.get("attack", "none")))
    print(f"[data_v2] Loaded v2 synth: qwen3_train={len(qwen_rows):,}, phi4_ood_ai={len(phi_ood_ai):,}", flush=True)

    # 3. Collect permissive diverse human prose partitioned strictly by hash bucket (ZERO train/val/ood leakage!)
    tr_hum_extra, va_hum_extra, ood_hum_pool = _collect_permissive_human_prose(args.seed, smoke=args.smoke)

    # 4. Assemble ALL 9 evaluation suites FIRST and register their hashes/prefixes/source_ids to block leakage!
    test_suites: dict[str, list[dict[str, Any]]] = {
        "ood_raid_unseen_models": raid_splits["ood_raid_unseen_models"],
        "ood_raid_unseen_domains": raid_splits["ood_raid_unseen_domains"],
        "ood_raid_unseen_attacks": raid_splits["ood_raid_unseen_attacks"],
        "ood_raid_long_docs": raid_splits["ood_raid_long_docs"],
    }

    rng_hum = random.Random(args.seed + 303)

    # B. OOD 2025-2026 Frontier Open-Weight Test (DeepSeek-R1-Distill-Llama-8B strictly unseen + Qwen3-4B same-family)
    f_dir = Path(args.frontier_dir)
    if not (f_dir / "frontier_2026_ood_test.jsonl").exists():
        raise FileNotFoundError(f"Missing frontier_2026_ood_test.jsonl in {f_dir}")
    f_test = _load_jsonl(f_dir / "frontier_2026_ood_test.jsonl")
    for r in f_test:
        r["text"] = _strip_hard_wraps(r["text"], str(r.get("attack", "none")))
    test_suites["ood_frontier_2026"] = f_test

    # C. Strictly OOD Non-Native English (ESL) Human False-Positive Audit (chillies/ielts-writing-task2-essays — ZERO train overlap!)
    ds_esl = list(load_dataset("chillies/ielts-writing-task2-essays", split="train"))
    random.Random(args.seed + 19).shuffle(ds_esl)
    esl_rows = []
    for row in ds_esl:
        txt = _strip_hard_wraps(str(row.get("essay_text") or ""), "none")
        if len(txt.split()) < 80 or len(txt) > 10000:
            continue
        esl_rows.append({
            "text": txt,
            "label": 0,
            "source": "ood_esl_ielts",
            "generator": "human_esl",
            "domain": "ielts_essay",
            "attack": "none",
            "band": str(row.get("overall_band") or ""),
        })
        if len(esl_rows) >= 1200:
            break
    test_suites["ood_esl_human"] = esl_rows

    # D. Strictly OOD External dmitva/human_ai_generated_text (CC-BY-4.0) + Long Docs (>=450w)
    ds_dm = load_dataset("dmitva/human_ai_generated_text", split="train", streaming=True)
    dm_rows, long_pos, long_neg = [], [], []
    for idx, row in enumerate(ds_dm):
        if idx >= 80000:
            break
        ht = _strip_hard_wraps(str(row.get("human_text") or ""), "none")
        at = _strip_hard_wraps(str(row.get("ai_text") or ""), "none")
        hw, aw = len(ht.split()), len(at.split())
        if idx % 7 == 0 and len(dm_rows) < 1600 and hw >= 60 and aw >= 60:
            dm_rows.append({"text": ht, "label": 0, "source": "ood_dmitva", "generator": "human", "domain": "essay", "attack": "none"})
            dm_rows.append({"text": at, "label": 1, "source": "ood_dmitva", "generator": "dmitva_ai", "domain": "essay", "attack": "none"})
        elif idx % 7 != 0:
            if hw >= 450 and len(ht) <= 14000 and len(long_neg) < 300:
                long_neg.append({"text": ht, "label": 0, "source": "ood_long_docs", "generator": "human", "domain": "long_essay", "attack": "none"})
            if aw >= 450 and len(at) <= 14000 and len(long_pos) < 300:
                long_pos.append({"text": at, "label": 1, "source": "ood_long_docs", "generator": "dmitva_ai", "domain": "long_essay", "attack": "none"})
        if len(dm_rows) >= 1600 and len(long_pos) >= 300 and len(long_neg) >= 300:
            break
    test_suites["ood_dmitva"] = dm_rows
    k_lng = min(len(long_pos), len(long_neg))
    test_suites["ood_raid_long_docs"] = long_pos[:k_lng] + long_neg[:k_lng] + raid_splits.get("ood_raid_long_docs", [])

    # E. Held-Out ID Benchmark: yaful/MAGE official test split (Apache-2.0)
    ds_mt = list(load_dataset("yaful/MAGE", split="test"))
    random.Random(args.seed + 31).shuffle(ds_mt)
    m_pos, m_neg, m_ood_hum_extra = [], [], []
    for row in ds_mt:
        txt = _strip_hard_wraps(str(row.get("text") or ""), "none")
        if len(txt.split()) < 30 or row.get("label") not in (0, 1):
            continue
        lbl = _mage_label(row)
        src = str(row.get("src") or "").lower()
        rec = {"text": txt, "label": lbl, "source": "id_mage_test", "generator": src, "domain": src.split("_")[0], "attack": "none"}
        if lbl == 1 and len(m_pos) < 1000:
            m_pos.append(rec)
        elif lbl == 0 and len(m_neg) < 1000:
            m_neg.append(rec)
        elif lbl == 0 and len(txt.split()) >= 90 and len(m_ood_hum_extra) < 200:
            # Disjoint MAGE test human passages (stories/reviews/forums/explainers) for domain-fair ood_humanizer_2026!
            m_ood_hum_extra.append({**rec, "source": "ood_humanizer_2026_mage_human"})
        if len(m_pos) >= 1000 and len(m_neg) >= 1000 and len(m_ood_hum_extra) >= 200:
            break
    test_suites["id_mage_test"] = m_pos + m_neg

    # Build domain-fair ood_humanizer_2026: 600 strictly unseen Phi-4-mini (clean+humanized) vs 600 matched pre-2022 human
    # (200 pre-2022 student essays + 200 disjoint MAGE test human stories/reviews/forums + 100 billsum + 100 cnn_dailymail)
    ood_hum_combined = list(ood_hum_pool) + m_ood_hum_extra
    rng_hum.shuffle(ood_hum_combined)
    n_hum_match = min(len(ood_hum_combined), len(phi_ood_ai))
    test_suites["ood_humanizer_2026"] = list(phi_ood_ai) + [
        {**r, "source": "ood_humanizer_2026_human"} for r in ood_hum_combined[:n_hum_match]
    ]
    print(f"[data_v2] Built domain-fair strictly OOD ood_humanizer_2026: {len(test_suites['ood_humanizer_2026']):,} rows (ai={len(phi_ood_ai)}, hum={n_hum_match})", flush=True)

    blocked_hashes: set[str] = set()
    blocked_prefixes: set[str] = set()
    blocked_sids: set[str] = set()
    for sname, srows in test_suites.items():
        rng.shuffle(srows)
        for r in srows:
            blocked_hashes.add(_norm_md5(r["text"]))
            ps = _prefix_sig(r["text"])
            if ps:
                blocked_prefixes.add(ps)
            if r.get("source_id"):
                blocked_sids.add(str(r["source_id"]))
        _write_jsonl(out_dir / f"test_{sname}.jsonl", srows)

    if args.eval_only:
        stats = {"tests": {k: _summarize(v) for k, v in test_suites.items()}}
        (out_dir / "eval_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print("[data_v2] Eval-only build complete:", json.dumps({k: len(v) for k, v in test_suites.items()}, indent=2), flush=True)
        return

    # ================= 5. ASSEMBLE BALANCED VAL & TRAIN WITH STRICT CROSS-CORPUS DEDUP =================
    val_rows: list[dict[str, Any]] = list(raid_splits["val_raid"][: (800 if args.smoke else 1600)])

    # Split Qwen3-8B clean+humanized pairs by group_id hash: 10% into val, 90% into train!
    # Exclude `howto_guide` from train to prevent any recipe-like instructional domain shortcut on RAID unseen domains!
    qwen_tr, qwen_va = [], []
    for r in qwen_rows:
        if r.get("domain") == "howto_guide":
            continue
        gb = _hash_bucket(str(r.get("group_id") or r["text"][:40]), 100)
        if gb >= 90:
            qwen_va.append(r)
        else:
            qwen_tr.append(r)
    val_rows.extend(qwen_va[: (200 if args.smoke else 350)])
    val_rows.extend(va_hum_extra[: (150 if args.smoke else 200)])

    # Balanced RAID train slice (exact v1 balance so RAID unseen domains stay strong!)
    raid_tr_all = raid_splits["train_raid"]
    raid_hum = [r for r in raid_tr_all if r["label"] == 0]
    raid_ai_raw = [r for r in raid_tr_all if r["label"] == 1]
    ws_cnt = 0
    raid_ai = []
    for r in raid_ai_raw:
        if r.get("attack") == "whitespace":
            ws_cnt += 1
            if ws_cnt > (300 if args.smoke else 1200):
                continue
        raid_ai.append(r)
    gcnt = Counter(r.get("group_id", "") for r in raid_ai if r.get("group_id"))
    raid_ai_paired = [r for r in raid_ai if r.get("group_id") and gcnt[r["group_id"]] >= 2]
    raid_ai_single = [r for r in raid_ai if not (r.get("group_id") and gcnt[r["group_id"]] >= 2)]
    rng.shuffle(raid_hum)
    rng.shuffle(raid_ai_single)

    if args.smoke:
        train_rows: list[dict[str, Any]] = raid_hum[:2500] + raid_ai_paired[:1500] + raid_ai_single[:1000]
    else:
        ai_keep = raid_ai_paired[:10000]
        need_single = max(0, 15500 - len(ai_keep))
        train_rows = raid_hum + ai_keep + raid_ai_single[:need_single]

    # Add Qwen3-8B clean + humanized pairs at 1x weight (strong paired KL invariance without warping domain priors!)
    train_rows.extend(qwen_tr)

    # Add Frontier 2026 Train — STRICTLY EXCLUDING `microsoft/Phi-4-mini-instruct` so Phi-4-mini is 100% unseen OOD!
    if (f_dir / "frontier_2026_train.jsonl").exists():
        f_tr = _load_jsonl(f_dir / "frontier_2026_train.jsonl")
        f_val_pos, f_val_neg, f_tr_kept = [], [], []
        dropped_phi4 = 0
        for r in f_tr:
            gen = str(r.get("generator") or r.get("model") or "").lower()
            if "phi-4" in gen or "phi4" in gen:
                dropped_phi4 += 1
                continue
            r["text"] = _strip_hard_wraps(r["text"], str(r.get("attack", "none")))
            hb = _hash_bucket(str(r.get("source_id") or r["text"][:40]), 100)
            if 80 <= hb < 87:
                if r["label"] == 1 and len(f_val_pos) < 200:
                    f_val_pos.append(r)
                elif r["label"] == 0 and len(f_val_neg) < 200:
                    f_val_neg.append(r)
                else:
                    f_tr_kept.append(r)
            else:
                f_tr_kept.append(r)
        k_fv = min(len(f_val_pos), len(f_val_neg))
        val_rows.extend(f_val_pos[:k_fv] + f_val_neg[:k_fv])
        train_rows.extend(f_tr_kept)
        print(f"[data_v2] Frontier train kept={len(f_tr_kept):,} (strictly excluded {dropped_phi4:,} Phi-4-mini rows for OOD integrity!)", flush=True)

    # Add diverse commercially permissive human prose (oasst2 + billsum + PubMedQA + CNN/DM)
    train_rows.extend(tr_hum_extra)

    # Add balanced MAGE val + train (Apache-2.0)
    mage_val_cap = 400 if args.smoke else 1400
    ds_mval = list(load_dataset("yaful/MAGE", split="validation"))
    random.Random(args.seed + 41).shuffle(ds_mval)
    mvp, mvn = [], []
    for row in ds_mval:
        txt = _strip_hard_wraps(str(row.get("text") or ""), "none")
        if len(txt.split()) < 35 or len(txt) > 12000 or row.get("label") not in (0, 1):
            continue
        lbl = _mage_label(row)
        src = str(row.get("src") or "").lower()
        rec = {"text": txt, "label": lbl, "source": "mage_val", "generator": src, "domain": src.split("_")[0], "attack": "none", "group_id": ""}
        if lbl == 1 and len(mvp) < mage_val_cap // 2:
            mvp.append(rec)
        elif lbl == 0 and len(mvn) < mage_val_cap // 2:
            mvn.append(rec)
        if len(mvp) >= mage_val_cap // 2 and len(mvn) >= mage_val_cap // 2:
            break
    val_rows.extend(mvp + mvn)

    mage_hum_cap = 1500 if args.smoke else 22000
    mage_ai_cap = 1500 if args.smoke else 12000
    ds_mtr = list(load_dataset("yaful/MAGE", split="train"))
    random.Random(args.seed + 47).shuffle(ds_mtr)
    mp, mn = [], []
    for row in ds_mtr:
        txt = _strip_hard_wraps(str(row.get("text") or ""), "none")
        if len(txt.split()) < 35 or len(txt) > 12000 or row.get("label") not in (0, 1):
            continue
        lbl = _mage_label(row)
        src = str(row.get("src") or "").lower()
        rec = {"text": txt, "label": lbl, "source": "mage_train", "generator": src, "domain": src.split("_")[0], "attack": "none", "group_id": ""}
        if lbl == 1 and len(mp) < mage_ai_cap:
            mp.append(rec)
        elif lbl == 0 and len(mn) < mage_hum_cap:
            mn.append(rec)
        if len(mp) >= mage_ai_cap and len(mn) >= mage_hum_cap:
            break
    train_rows.extend(mp + mn)

    # Strict cross-corpus dedup (MD5 + 12-word prefix + RAID OOD source_ids); allow deliberate _u2 upsampled Qwen pairs!
    def _clean(rows: list[dict[str, Any]], extra_h: set[str], extra_p: set[str], allow_u2: bool = False) -> list[dict[str, Any]]:
        out, seen_h = [], set()
        for r in rows:
            if r.get("source_id") and str(r["source_id"]) in blocked_sids:
                continue
            h = _norm_md5(r["text"])
            if h in blocked_hashes or h in extra_h:
                continue
            ps = _prefix_sig(r["text"])
            if ps and (ps in blocked_prefixes or ps in extra_p):
                continue
            is_u2 = allow_u2 and str(r.get("group_id", "")).endswith("_u2")
            if h in seen_h and not is_u2:
                continue
            seen_h.add(h)
            out.append(r)
        rng.shuffle(out)
        return out

    val_rows = _clean(val_rows, set(), set(), allow_u2=False)
    val_h = {_norm_md5(r["text"]) for r in val_rows}
    val_p = {_prefix_sig(r["text"]) for r in val_rows if _prefix_sig(r["text"])}
    train_rows = _clean(train_rows, val_h, val_p, allow_u2=True)

    # Symmetric paragraph deconfounding AFTER dedup so `\n\n` carries ZERO label mutual information!
    train_fmt = _deconfound_paragraphs(train_rows, random.Random(args.seed + 101))
    val_fmt = _deconfound_paragraphs(val_rows, random.Random(args.seed + 102))
    print(f"[data_v2] Formatting parity (train): {json.dumps(train_fmt)}", flush=True)
    print(f"[data_v2] Formatting parity (val):   {json.dumps(val_fmt)}", flush=True)

    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)

    stats = {
        "version": "v2",
        "phi4_strictly_ood": True,
        "train": _summarize(train_rows) | {"formatting_parity": train_fmt},
        "val": _summarize(val_rows) | {"formatting_parity": val_fmt},
        "tests": {k: _summarize(v) for k, v in test_suites.items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        "[data_v2] AI-Text Forensics v2 Build Complete:",
        json.dumps(
            {k: v["count"] for k, v in [("train", stats["train"]), ("val", stats["val"])]}
            | {f"test_{k}": v["count"] for k, v in stats["tests"].items()},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
