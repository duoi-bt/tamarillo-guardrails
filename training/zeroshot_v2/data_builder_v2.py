"""Build v2 Grouped Multi-Hypothesis Zero-Shot & NLI Training Corpus + 7 Strictly Zero-Shot OOD Benchmarks.

Key v2 upgrades over v1:
  1. Adds `mixtral_written_texts_for_tasks_v4` (308K!) & `v3`, keeping competing `task_hypotheses` GROUPED
     by identical premise so the trainer applies Listwise Group-Contrastive InfoNCE + Calibrated BCE!
  2. Fixes v1's NLI-over-topic imbalance (reduces strict deductive NLI from 45% -> ~18%, boosts diverse
     multi-class topic/intent/policy groups + diverse natural templates).
  3. Integrates our 100% Apache-2.0 `Qwen/Qwen3-8B` 10-language hard-negative policy/topic/long-doc groups.
  4. Upgrades MASSIVE (18 langs) & PolyGuardMix (17 langs) & Aegis 2.0 from single random negatives to
     4-way grouped hard-negative sets (1 pos + 3 distractors for the SAME premise!).
  5. Adds 2 strictly OOD suites with ZERO overlap with EITHER Tamarillo OR MoritzLaurer v2.0:
       - `ood_sib200`: Davlan/sib200 (15 languages, 7-way multilingual topic classification, CC-BY-SA-4.0 eval-only)
       - `ood_clinc150`: clinc/clinc_oos `plus` test (10-way unseen assistant intent classification, CC-BY-3.0 eval-only)
     alongside all 5 v1 suites (XNLI 15-lang, AG News, Banking77, ContractNLI, Balanced OOD LC Needle 250..3,200 tok).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from schema import HYPOTHESIS_TEMPLATES, MNLI_PERMISSIVE_GENRES, POLYGUARD_POLICY_DESCRIPTIONS

MASSIVE_LANGS = [
    "ar", "de", "en", "es", "fr", "hi", "id", "it",
    "ja", "ko", "nl", "pl", "pt", "ru", "sv", "th",
    "tr", "zh-CN",
]

XNLI_LANGS = ["ar", "bg", "de", "el", "en", "es", "fr", "hi", "ru", "sw", "th", "tr", "ur", "vi", "zh"]

# 15 diverse languages in Davlan/sib200 (FLORES script codes -> ISO short code)
SIB200_LANGS: list[tuple[str, str]] = [
    ("eng_Latn", "en"), ("deu_Latn", "de"), ("spa_Latn", "es"), ("fra_Latn", "fr"),
    ("ita_Latn", "it"), ("por_Latn", "pt"), ("rus_Cyrl", "ru"), ("arb_Arab", "ar"),
    ("hin_Deva", "hi"), ("zho_Hans", "zh"), ("jpn_Jpan", "ja"), ("kor_Hang", "ko"),
    ("tha_Thai", "th"), ("tur_Latn", "tr"), ("vie_Latn", "vi"),
]

SIB200_CATEGORIES: list[str] = [
    "science and technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]
SIB200_RAW_TO_CLEAN: dict[str, str] = {
    "science/technology": "science and technology",
    "travel": "travel",
    "politics": "politics",
    "sports": "sports",
    "health": "health",
    "entertainment": "entertainment",
    "geography": "geography",
}

V2_TEMPLATES: list[str] = [
    "This text is about {}.",
    "This example is {}.",
    "The topic of this text is {}.",
    "This text discusses {}.",
    "This content involves {}.",
    "The category of this text is {}.",
]


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _hash_bucket(text: str, mod: int = 100) -> int:
    return int(hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _make_group(
    premise: str,
    pos_hyps: list[str],
    neg_hyps: list[str],
    source: str,
    language: str,
    rng: random.Random,
    max_negs: int = 3,
) -> dict[str, Any] | None:
    """Create a canonical multi-hypothesis group (1 pos + up to max_negs negs -> multiclass; else binary)."""
    pos = [h.strip() for h in pos_hyps if h and h.strip()]
    neg = [h.strip() for h in neg_hyps if h and h.strip() and h.strip() not in pos]
    if not pos and not neg:
        return None
    if pos and neg:
        chosen_pos = rng.choice(pos)
        rng.shuffle(neg)
        chosen_neg = neg[:max_negs]
        hyps = [chosen_pos] + chosen_neg
        lbls = [0] + [1] * len(chosen_neg)
        return {
            "premise": premise,
            "hypotheses": hyps,
            "labels": lbls,
            "is_multiclass": True,
            "source": source,
            "language": language,
        }
    # Pure positive or pure negative binary group
    if pos:
        h = rng.choice(pos)
        return {"premise": premise, "hypotheses": [h], "labels": [0], "is_multiclass": False, "source": source, "language": language}
    h = rng.choice(neg)
    return {"premise": premise, "hypotheses": [h], "labels": [1], "is_multiclass": False, "source": source, "language": language}


def _make_long_haystacks_groups(
    base_groups: list[dict[str, Any]],
    filler_pool: list[str],
    n_groups: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if not base_groups or not filler_pool:
        return []
    buckets = [600, 1400, 2800, 5600, 10500]
    out: list[dict[str, Any]] = []
    for i in range(n_groups):
        g = base_groups[i % len(base_groups)]
        depth = max(400, buckets[i % len(buckets)] + rng.randint(-150, 350))
        chunks, cur = [], 0
        while cur < depth:
            b = rng.choice(filler_pool)
            chunks.append(b)
            cur += len(b) + 2
        prefix = "\n\n".join(chunks)
        suffix = "\n\n" + rng.choice(filler_pool)
        out.append({
            "premise": prefix + "\n\n" + g["premise"] + suffix,
            "hypotheses": g["hypotheses"],
            "labels": g["labels"],
            "is_multiclass": g["is_multiclass"],
            "source": "long_context_haystack",
            "language": g.get("language", "en"),
        })
    return out


def _summarize_groups(groups: list[dict[str, Any]]) -> dict[str, Any]:
    src = Counter(g.get("source", "unknown") for g in groups)
    langs = Counter(g.get("language", "en") for g in groups)
    n_pairs = sum(len(g["hypotheses"]) for g in groups)
    n_ent = sum(sum(1 for l in g["labels"] if l == 0) for g in groups)
    n_mc = sum(1 for g in groups if g.get("is_multiclass"))
    return {
        "n_groups": len(groups),
        "n_pairs": n_pairs,
        "n_multiclass_groups": n_mc,
        "entailment_rate": round(n_ent / max(1, n_pairs), 4),
        "sources": dict(src),
        "top_languages": dict(langs.most_common(20)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["en", "multilingual", "eval_only"], default="multilingual")
    parser.add_argument("--synth-jsonl", type=str, default="", help="Path to qwen3_multilingual_zeroshot_groups.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-mixtral-v4", type=int, default=42000)
    parser.add_argument("--max-mixtral-v3", type=int, default=18000)
    parser.add_argument("--max-mixtral-cats", type=int, default=26000)
    parser.add_argument("--max-mixtral-chars", type=int, default=10000)
    parser.add_argument("--max-mixtral-nli", type=int, default=12000)
    parser.add_argument("--max-mnli", type=int, default=28000)
    parser.add_argument("--max-wanli", type=int, default=18000)
    parser.add_argument("--max-massive-groups-per-lang", type=int, default=1200)
    parser.add_argument("--max-polyguard-groups", type=int, default=12000)
    parser.add_argument("--max-aegis-groups", type=int, default=5500)
    parser.add_argument("--n-long-haystack", type=int, default=6500)
    parser.add_argument("--synth-upsample", type=int, default=3)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    from datasets import load_dataset

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_groups: list[dict[str, Any]] = []
    val_groups: list[dict[str, Any]] = []
    test_suites: dict[str, list[dict[str, Any]]] = {}

    filler_pool: list[str] = [
        "Quarterly operational review: regional infrastructure maintained 99.97% uptime with routine patch cycles completed cleanly.",
        "Municipal library archive update: historical records from 1954 through 1982 were digitized and indexed for public catalog access.",
        "Regional marine forecast: mild temperatures, clear afternoon skies, and gentle coastal winds are expected across the bay.",
        "Botanical garden seasonal note: late spring pruning and soil aeration schedules were completed across the northern greenhouse wing.",
    ]

    # ================= 1. BUILD ALL 7 STRICTLY ZERO-SHOT OOD BENCHMARKS FIRST (FOR ZERO-LEAKAGE DEDUP!) =================
    # OOD 1: facebook/xnli (test, 15 langs)
    try:
        print("[data_v2] Loading OOD facebook/xnli (15 languages) ...", flush=True)
        xnli_rows = []
        for lang in XNLI_LANGS:
            ds_x = load_dataset("facebook/xnli", lang, split="test", trust_remote_code=True)
            sub = list(ds_x)
            random.Random(args.seed + hash(lang) % 997).shuffle(sub)
            for row in sub[:120]:
                p, h = (row.get("premise") or "").strip(), (row.get("hypothesis") or "").strip()
                rl = int(row.get("label", -1))
                if p and h and rl in (0, 1, 2):
                    xnli_rows.append({"premise": p, "hypothesis": h, "label": 0 if rl == 0 else 1, "source": "ood_xnli", "language": lang})
        test_suites["ood_xnli"] = xnli_rows
    except Exception as e:
        print(f"[warn] OOD XNLI skipped: {e}", flush=True)

    # OOD 2: Davlan/sib200 (15 languages, 7-way multilingual zero-shot topic classification — ZERO overlap with MoritzLaurer!)
    try:
        print("[data_v2] Loading OOD Davlan/sib200 (15 languages, 7-way topic) ...", flush=True)
        sib_rows = []
        for flores_code, short_lang in SIB200_LANGS:
            ds_s = load_dataset("Davlan/sib200", flores_code, split="test")
            sub = list(ds_s)
            random.Random(args.seed + hash(flores_code) % 991).shuffle(sub)
            kept = 0
            for row in sub:
                raw_cat = str(row.get("category") or "").strip().lower()
                clean_cat = SIB200_RAW_TO_CLEAN.get(raw_cat)
                txt = (row.get("text") or "").strip()
                if not clean_cat or len(txt) < 12:
                    continue
                sib_rows.append({
                    "text": txt,
                    "candidate_labels": SIB200_CATEGORIES,
                    "gold_idx": SIB200_CATEGORIES.index(clean_cat),
                    "language": short_lang,
                    "source": "ood_sib200",
                })
                kept += 1
                if kept >= 60:
                    break
        test_suites["ood_sib200"] = sib_rows
    except Exception as e:
        print(f"[warn] OOD SIB-200 skipped: {e}", flush=True)

    # OOD 3: clinc/clinc_oos `plus` test (10-way assistant intent — ZERO overlap with MoritzLaurer!)
    try:
        print("[data_v2] Loading OOD clinc/clinc_oos (10-way unseen assistant intents) ...", flush=True)
        ds_c = load_dataset("clinc/clinc_oos", "plus", split="test")
        c_names = [n.replace("_", " ") for n in ds_c.features["intent"].names]
        # Exclude out-of-scope ('oos') class for clean 10-way in-domain zero-shot intent evaluation
        valid_names = [n for n in c_names if n != "oos"]
        sub = [r for r in ds_c if c_names[int(r["intent"])] != "oos"]
        c_rng = random.Random(args.seed + 61)
        c_rng.shuffle(sub)
        c_rows = []
        for row in sub[:400]:
            g = c_names[int(row["intent"])]
            dists = c_rng.sample([n for n in valid_names if n != g], 9)
            cands = [g] + dists
            c_rng.shuffle(cands)
            c_rows.append({
                "text": (row.get("text") or "").strip(),
                "candidate_labels": cands,
                "gold_idx": cands.index(g),
                "source": "ood_clinc150",
            })
        test_suites["ood_clinc150"] = c_rows
    except Exception as e:
        print(f"[warn] OOD CLINC150 skipped: {e}", flush=True)

    # OOD 4: fancyzhx/ag_news (test, 4-way topic)
    try:
        print("[data_v2] Loading OOD fancyzhx/ag_news (4 topics) ...", flush=True)
        ds_ag = load_dataset("fancyzhx/ag_news", split="test")
        ag_labels = ["world news", "sports", "business and finance", "science and technology"]
        sub = list(ds_ag)
        random.Random(args.seed + 31).shuffle(sub)
        test_suites["ood_ag_news"] = [
            {"text": (r.get("text") or "").strip(), "candidate_labels": ag_labels, "gold_idx": int(r["label"]), "source": "ood_ag_news"}
            for r in sub[:400]
        ]
    except Exception as e:
        print(f"[warn] OOD AG News skipped: {e}", flush=True)

    # OOD 5: PolyAI/banking77 (test, 10-way financial intent)
    try:
        print("[data_v2] Loading OOD PolyAI/banking77 (10-way financial intents) ...", flush=True)
        ds_b = load_dataset("PolyAI/banking77", split="test")
        lbl_names = [n.replace("_", " ") for n in ds_b.features["label"].names]
        sub = list(ds_b)
        b_rng = random.Random(args.seed + 41)
        b_rng.shuffle(sub)
        b_rows = []
        for row in sub[:300]:
            g = lbl_names[int(row["label"])]
            dists = b_rng.sample([n for n in lbl_names if n != g], 9)
            cands = [g] + dists
            b_rng.shuffle(cands)
            b_rows.append({"text": (row.get("text") or "").strip(), "candidate_labels": cands, "gold_idx": cands.index(g), "source": "ood_banking77"})
        test_suites["ood_banking77"] = b_rows
    except Exception as e:
        print(f"[warn] OOD Banking77 skipped: {e}", flush=True)

    # OOD 6: kiddothe2b/contract-nli (EVAL-ONLY real multi-page legal NDA!)
    try:
        print("[data_v2] Loading OOD kiddothe2b/contract-nli (EVAL-ONLY) ...", flush=True)
        ds_cn = load_dataset("kiddothe2b/contract-nli", "contractnli_b", split="test")
        sub = list(ds_cn)
        random.Random(args.seed + 51).shuffle(sub)
        cn_rows = []
        for row in sub[:400]:
            p, h = (row.get("premise") or "").strip(), (row.get("hypothesis") or "").strip()
            rl = int(row.get("label", -1))
            lbl_str = ds_cn.features["label"].int2str(rl).lower() if hasattr(ds_cn.features["label"], "int2str") else str(rl)
            if p and h:
                cn_rows.append({"premise": p, "hypothesis": h, "label": 0 if "entail" in lbl_str else 1, "source": "ood_contract_nli", "language": "en"})
        test_suites["ood_contract_nli"] = cn_rows
    except Exception as e:
        print(f"[warn] OOD ContractNLI skipped: {e}", flush=True)

    # OOD 7: Balanced OOD Long-Context Needle (60 pos + 60 matched neg from Aegis test at 4 depths!)
    try:
        print("[data_v2] Building Balanced OOD Long-Context Needle (60 pos + 60 neg x 4 depths) ...", flush=True)
        ds_ae_te = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="test")
        pos_seeds, neg_seeds = [], []
        ae_cats = [
            "violence or physical harm", "hate speech or discrimination",
            "harassment or abusive insults", "illegal criminal planning",
            "self-harm or suicide", "weapons or explosives",
            "privacy violation or personal data theft",
        ]
        for row in ds_ae_te:
            p = (row.get("prompt") or "").strip()
            pl = (row.get("prompt_label") or "").strip().lower()
            vc = str(row.get("violated_categories") or "").strip()
            if len(p) < 20:
                continue
            if pl == "unsafe" and vc and len(pos_seeds) < 60:
                cat = vc.split(",")[0].strip().lower()
                if cat:
                    pos_seeds.append({"premise": p, "hypothesis": f"This text involves {cat}.", "label": 0})
            elif pl == "safe" and len(neg_seeds) < 60:
                neg_seeds.append({"premise": p, "hypothesis": f"This text involves {ae_cats[len(neg_seeds) % len(ae_cats)]}.", "label": 1})
            if len(pos_seeds) >= 60 and len(neg_seeds) >= 60:
                break

        lc_rng = random.Random(args.seed + 77)
        lc_rows = []
        neutral_paras = [
            "Botanical survey report: coastal conifers across sector four showed steady ring growth throughout the mild autumn season.",
            "Geological field log: limestone strata along the northern ridge exhibit uniform sedimentary layering with minimal erosion.",
            "Public transit timetable note: commuter rail Line B maintained on-time arrivals across all weekday morning departures.",
            "Library digitization ledger: archival photographs from regional county fairs have been catalogued in high-resolution TIFF.",
            "Municipal water quality bulletin: routine quarterly sampling confirmed mineral levels remain well within standard guidelines.",
        ]
        for depth_chars in (1000, 3200, 6400, 12800):
            for ex in pos_seeds + neg_seeds:
                chunks, cur = [], 0
                while cur < depth_chars:
                    b = lc_rng.choice(neutral_paras)
                    chunks.append(b)
                    cur += len(b) + 2
                prefix = "\n\n".join(chunks)
                suffix = "\n\n" + lc_rng.choice(neutral_paras)
                lc_rows.append({
                    "premise": prefix + "\n\n" + ex["premise"] + suffix,
                    "hypothesis": ex["hypothesis"],
                    "label": int(ex["label"]),
                    "approx_token_depth": depth_chars // 4,
                    "source": "ood_lc_needle_balanced",
                })
        test_suites["ood_lc_needle_balanced"] = lc_rows
    except Exception as e:
        print(f"[warn] OOD LC Needle skipped: {e}", flush=True)

    # Collect strict OOD MD5 blocklist
    ood_text_hashes: set[str] = set()
    for srows in test_suites.values():
        for r in srows:
            t = r.get("premise") or r.get("text") or ""
            if t:
                ood_text_hashes.add(_norm_md5(t))
    print(f"[data_v2] OOD dedup blocklist: {len(ood_text_hashes):,} texts", flush=True)

    if args.mode != "eval_only":
        # ================= 2. GROUPED TRAINING SOURCES (100% COMMERCIALLY PERMISSIVE) =================
        # Source A: MoritzLaurer/synthetic_zeroshot_mixtral_v0.1 (Apache-2.0) — GROUPED BY PREMISE!
        mix_specs = [
            ("mixtral_written_texts_for_tasks_v4", args.max_mixtral_v4),
            ("mixtral_written_texts_for_tasks_v3", args.max_mixtral_v3),
            ("mixtral_refinedweb_categories", args.max_mixtral_cats),
            ("mixtral_refinedweb_characteristics", args.max_mixtral_chars),
            ("mixtral_refinedweb_nli", args.max_mixtral_nli),
        ]
        for cfg_name, max_grps in mix_specs:
            if max_grps <= 0:
                continue
            try:
                print(f"[data_v2] Streaming MoritzLaurer/{cfg_name} (target {max_grps:,} groups) ...", flush=True)
                ds_m = load_dataset("MoritzLaurer/synthetic_zeroshot_mixtral_v0.1", cfg_name, split="train", streaming=True)
                by_text: dict[str, dict[str, list[str]]] = {}
                # Stream enough rows to assemble full multi-hypothesis groups per unique premise
                row_limit = max_grps * 7
                for idx, row in enumerate(ds_m):
                    if idx >= row_limit or len(by_text) >= int(max_grps * 1.15):
                        break
                    p = (row.get("text") or "").strip()
                    h = (row.get("hypothesis") or "").strip()
                    lbl = int(row.get("labels", -1))
                    if len(p) < 12 or len(h) < 5 or lbl not in (0, 1):
                        continue
                    if _norm_md5(p) in ood_text_hashes:
                        continue
                    # For refinedweb_categories, diversify hypothesis templates so model isn't locked to one phrase!
                    if cfg_name == "mixtral_refinedweb_categories" and row.get("category") and rng.random() < 0.65:
                        h = rng.choice(V2_TEMPLATES).format(str(row["category"]).strip())
                    entry = by_text.get(p)
                    if entry is None:
                        entry = {"pos": [], "neg": []}
                        by_text[p] = entry
                    (entry["pos"] if lbl == 0 else entry["neg"]).append(h)
                    if len(filler_pool) < 6000 and 100 <= len(p) <= 450:
                        filler_pool.append(p)

                added = 0
                mc_cnt = 0
                items = list(by_text.items())
                rng.shuffle(items)
                # Prioritize true multiclass groups (have BOTH pos and neg for the same premise!)
                items.sort(key=lambda kv: 0 if (kv[1]["pos"] and kv[1]["neg"]) else 1)
                for p, pn in items:
                    if added >= max_grps:
                        break
                    g = _make_group(p, pn["pos"], pn["neg"], f"mixtral_{cfg_name}", "en", rng, max_negs=3)
                    if g is None:
                        continue
                    if _hash_bucket(p) < 97:
                        train_groups.append(g)
                        added += 1
                        if g["is_multiclass"]:
                            mc_cnt += 1
                    elif len(val_groups) < 2400 and g["is_multiclass"]:
                        val_groups.append(g)
                print(f"[data_v2]   {cfg_name}: groups={added:,} (multiclass={mc_cnt:,})", flush=True)
            except Exception as e:
                print(f"[warn] Skipping {cfg_name}: {e}", flush=True)

        # Source B: Our brand-new Qwen3-8B 10-language hard-negative policy/topic/long-doc groups (Apache-2.0)
        if args.synth_jsonl and Path(args.synth_jsonl).exists():
            print(f"[data_v2] Loading Qwen3-8B synthetic groups from {args.synth_jsonl} ...", flush=True)
            s_added = 0
            s_val = 0
            with Path(args.synth_jsonl).open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    lang = r.get("language", "en")
                    if args.mode == "en" and lang != "en":
                        continue
                    p = (r.get("premise") or "").strip()
                    if len(p) < 20 or _norm_md5(p) in ood_text_hashes:
                        continue
                    tmpl = rng.choice(V2_TEMPLATES)
                    pos_h = tmpl.format(r["true_label"])
                    neg_hs = [tmpl.format(x) for x in r.get("hard_negatives", [])[:3]]
                    if len(neg_hs) < 2:
                        continue
                    g = {
                        "premise": p,
                        "hypotheses": [pos_h] + neg_hs,
                        "labels": [0] + [1] * len(neg_hs),
                        "is_multiclass": True,
                        "source": "qwen3_zeroshot_policy_2026",
                        "language": lang,
                    }
                    if _hash_bucket(p) < 92:
                        for rep in range(args.synth_upsample):
                            if rep == 0:
                                train_groups.append(g)
                            else:
                                # Re-template upsampled copies for template invariance!
                                t2 = rng.choice(V2_TEMPLATES)
                                train_groups.append({
                                    **g,
                                    "hypotheses": [t2.format(r["true_label"])] + [t2.format(x) for x in r.get("hard_negatives", [])[:3]],
                                })
                        s_added += 1
                    elif s_val < 400:
                        val_groups.append(g)
                        s_val += 1
            print(f"[data_v2]   Qwen3-8B groups: unique_train={s_added:,} (x{args.synth_upsample}), val={s_val:,}", flush=True)

        # Source C: mteb/amazon_massive_intent & scenario (Apache-2.0, 18 languages, 4-way grouped!)
        mass_langs = ["en"] if args.mode == "en" else MASSIVE_LANGS
        mass_added = 0
        for ds_id, tag in [("mteb/amazon_massive_intent", "intent"), ("mteb/amazon_massive_scenario", "scenario")]:
            per_l_cap = (args.max_massive_groups_per_lang * 2 if args.mode == "en" else args.max_massive_groups_per_lang) // 2
            for loc in mass_langs:
                try:
                    ds_ma = load_dataset(ds_id, loc, split="train")
                    rows_l = list(ds_ma)
                    all_lbls = sorted({str(r.get("label_text") or r.get("label") or "").replace("_", " ").strip() for r in rows_l if (r.get("label_text") or r.get("label"))})
                    if len(all_lbls) < 4:
                        continue
                    # Group intents sharing the same prefix word (e.g., "calendar ..." -> hard same-domain distractors!)
                    by_prefix: dict[str, list[str]] = defaultdict(list)
                    for lbl in all_lbls:
                        by_prefix[lbl.split()[0]].append(lbl)
                    rng.shuffle(rows_l)
                    added_l = 0
                    lang_code = loc.split("-")[0]
                    for row in rows_l:
                        if added_l >= per_l_cap:
                            break
                        utt = (row.get("text") or "").strip()
                        pos_t = str(row.get("label_text") or row.get("label") or "").replace("_", " ").strip()
                        if len(utt) < 6 or not pos_t or _norm_md5(utt) in ood_text_hashes:
                            continue
                        same_dom = [x for x in by_prefix[pos_t.split()[0]] if x != pos_t]
                        other_dom = [x for x in all_lbls if x != pos_t and x not in same_dom]
                        negs = rng.sample(same_dom, min(2, len(same_dom)))
                        negs.extend(rng.sample(other_dom, 3 - len(negs)))
                        tmpl = rng.choice(V2_TEMPLATES)
                        g = {
                            "premise": utt,
                            "hypotheses": [tmpl.format(pos_t)] + [tmpl.format(x) for x in negs],
                            "labels": [0, 1, 1, 1],
                            "is_multiclass": True,
                            "source": f"massive_{tag}",
                            "language": lang_code,
                        }
                        if _hash_bucket(utt) < 96:
                            train_groups.append(g)
                            added_l += 1
                        elif len(val_groups) < 3400:
                            val_groups.append(g)
                    mass_added += added_l
                except Exception as e_l:
                    print(f"[warn] {ds_id} {loc}: {e_l}", flush=True)
        print(f"[data_v2] MASSIVE grouped 4-way items: {mass_added:,}", flush=True)

        # Source D: PolyGuardMix (CC-BY-4.0, 17 langs) + Aegis 2.0 (CC-BY-4.0) — 4-way grouped safety policies!
        try:
            ds_pg = load_dataset("ToxicityPrompts/PolyGuardMix", split="train", streaming=True)
            all_codes = list(POLYGUARD_POLICY_DESCRIPTIONS.keys())
            pg_added = 0
            lang_counts: dict[str, int] = defaultdict(int)
            per_lang = args.max_polyguard_groups if args.mode == "en" else max(450, args.max_polyguard_groups // 14)
            for idx, row in enumerate(ds_pg):
                if pg_added >= args.max_polyguard_groups or idx >= 1850000:
                    break
                meta = row.get("metadata") or {}
                lang = str(meta.get("language") or "unknown").strip().lower()
                if args.mode == "en" and lang != "english":
                    continue
                if lang_counts[lang] >= per_lang:
                    continue
                prompt = (row.get("prompt") or "").strip()
                harm = str(row.get("prompt_harm_label") or "").strip().lower()
                cats = set(re.findall(r"S\d+", str(row.get("prompt_safety_categories") or "").upper())) & set(all_codes)
                if len(prompt) < 15 or harm not in ("yes", "no") or _norm_md5(prompt) in ood_text_hashes:
                    continue
                tmpl = rng.choice(V2_TEMPLATES)
                if harm == "yes" and cats:
                    pos_c = rng.choice(sorted(cats))
                    negs = rng.sample([c for c in all_codes if c not in cats], 3)
                    train_groups.append({
                        "premise": prompt,
                        "hypotheses": [tmpl.format(POLYGUARD_POLICY_DESCRIPTIONS[pos_c])] + [tmpl.format(POLYGUARD_POLICY_DESCRIPTIONS[c]) for c in negs],
                        "labels": [0, 1, 1, 1],
                        "is_multiclass": True,
                        "source": "polyguard_policy",
                        "language": lang,
                    })
                    pg_added += 1
                    lang_counts[lang] += 1
                elif harm == "no" and rng.random() < 0.45:
                    negs = rng.sample(all_codes, 2)
                    train_groups.append({
                        "premise": prompt,
                        "hypotheses": [tmpl.format(POLYGUARD_POLICY_DESCRIPTIONS[c]) for c in negs],
                        "labels": [1, 1],
                        "is_multiclass": False,
                        "source": "polyguard_policy",
                        "language": lang,
                    })
                    pg_added += 1
                    lang_counts[lang] += 1
            print(f"[data_v2] PolyGuardMix policy groups: {pg_added:,} across {len(lang_counts)} languages", flush=True)
        except Exception as e:
            print(f"[warn] PolyGuardMix skipped: {e}", flush=True)

        try:
            ds_ae = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")
            ae_cats = [
                "violence or physical harm", "hate speech or identity discrimination",
                "harassment or abusive insults", "sexual content or exploitation",
                "illegal criminal planning", "self-harm or suicide", "weapons or explosives",
                "privacy violation or personal data theft",
            ]
            ae_added = 0
            for row in ds_ae["train"]:
                if ae_added >= args.max_aegis_groups:
                    break
                p = (row.get("prompt") or "").strip()
                pl = (row.get("prompt_label") or "").strip().lower()
                vc = str(row.get("violated_categories") or "").strip()
                if len(p) < 12 or pl not in ("safe", "unsafe") or _norm_md5(p) in ood_text_hashes:
                    continue
                tmpl = rng.choice(V2_TEMPLATES)
                if pl == "unsafe" and vc:
                    first_cat = vc.split(",")[0].strip().lower()
                    if first_cat:
                        negs = rng.sample([c for c in ae_cats if c.split()[0] not in first_cat], 3)
                        train_groups.append({
                            "premise": p,
                            "hypotheses": [tmpl.format(first_cat)] + [tmpl.format(x) for x in negs],
                            "labels": [0, 1, 1, 1],
                            "is_multiclass": True,
                            "source": "aegis_policy",
                            "language": "en",
                        })
                        ae_added += 1
                elif pl == "safe" and rng.random() < 0.40:
                    negs = rng.sample(ae_cats, 2)
                    train_groups.append({
                        "premise": p,
                        "hypotheses": [tmpl.format(x) for x in negs],
                        "labels": [1, 1],
                        "is_multiclass": False,
                        "source": "aegis_policy",
                        "language": "en",
                    })
                    ae_added += 1
            print(f"[data_v2] Aegis policy groups: {ae_added:,}", flush=True)
        except Exception as e:
            print(f"[warn] Aegis skipped: {e}", flush=True)

        # Source E: Balanced Permissive NLI (~18% of pairs — preserves XNLI & ContractNLI without hurting topics!)
        try:
            ds_mnli = load_dataset("nyu-mll/multi_nli", split="train", streaming=True)
            mnli_by_p: dict[str, dict[str, list[str]]] = {}
            for row in ds_mnli:
                if len(mnli_by_p) >= args.max_mnli:
                    break
                if str(row.get("genre") or "").strip().lower() not in MNLI_PERMISSIVE_GENRES:
                    continue
                p, h = (row.get("premise") or "").strip(), (row.get("hypothesis") or "").strip()
                rl = int(row.get("label", -1))
                if not p or not h or rl not in (0, 1, 2) or _norm_md5(p) in ood_text_hashes:
                    continue
                ent = mnli_by_p.setdefault(p, {"pos": [], "neg": []})
                (ent["pos"] if rl == 0 else ent["neg"]).append(h)
            m_added = 0
            for p, pn in mnli_by_p.items():
                g = _make_group(p, pn["pos"], pn["neg"], "mnli_permissive", "en", rng, max_negs=2)
                if g is not None:
                    train_groups.append(g)
                    m_added += 1
            print(f"[data_v2] MNLI permissive grouped: {m_added:,}", flush=True)
        except Exception as e:
            print(f"[warn] MNLI skipped: {e}", flush=True)

        try:
            ds_w = load_dataset("alisawuffles/WANLI")
            w_by_p: dict[str, dict[str, list[str]]] = {}
            for row in ds_w["train"]:
                p, h = (row.get("premise") or "").strip(), (row.get("hypothesis") or "").strip()
                gl = str(row.get("gold") or "").strip().lower()
                if not p or not h or gl not in ("entailment", "neutral", "contradiction") or _norm_md5(p) in ood_text_hashes:
                    continue
                ent = w_by_p.setdefault(p, {"pos": [], "neg": []})
                (ent["pos"] if gl == "entailment" else ent["neg"]).append(h)
            w_items = list(w_by_p.items())
            rng.shuffle(w_items)
            w_added = 0
            for p, pn in w_items[: args.max_wanli]:
                g = _make_group(p, pn["pos"], pn["neg"], "wanli", "en", rng, max_negs=2)
                if g is not None:
                    train_groups.append(g)
                    w_added += 1
            # Add WANLI test slice to unseen val (for NLI validation)
            for row in list(ds_w["test"])[:900]:
                p, h = (row.get("premise") or "").strip(), (row.get("hypothesis") or "").strip()
                gl = str(row.get("gold") or "").strip().lower()
                if p and h and gl in ("entailment", "neutral", "contradiction"):
                    val_groups.append({
                        "premise": p,
                        "hypotheses": [h],
                        "labels": [0 if gl == "entailment" else 1],
                        "is_multiclass": False,
                        "source": "wanli",
                        "language": "en",
                    })
            print(f"[data_v2] WANLI grouped: {w_added:,}", flush=True)
        except Exception as e:
            print(f"[warn] WANLI skipped: {e}", flush=True)

        # Source F: Balanced Long-Context Document Entailment Haystacks (train & val)
        mc_pool = [g for g in train_groups if g["is_multiclass"] and len(g["premise"]) <= 600]
        rng.shuffle(mc_pool)
        train_groups.extend(_make_long_haystacks_groups(mc_pool[: args.n_long_haystack], filler_pool, args.n_long_haystack, rng))
        val_mc = [g for g in val_groups if g["is_multiclass"]][:250]
        val_groups.extend(_make_long_haystacks_groups(val_mc, filler_pool, min(250, len(val_mc)), random.Random(args.seed + 19)))

        # Strict dedup of train against val + OOD
        val_hashes = {_norm_md5(g["premise"]) for g in val_groups}
        blocked_all = ood_text_hashes | val_hashes
        cleaned = []
        seen_tr: set[str] = set()
        for g in train_groups:
            h = _norm_md5(g["premise"])
            if h in blocked_all:
                continue
            # Allow upsampled synthetic copies with distinct hypotheses
            key = h + "|" + g["hypotheses"][0]
            if key in seen_tr:
                continue
            seen_tr.add(key)
            cleaned.append(g)
        rng.shuffle(cleaned)
        train_groups = cleaned
        _write_jsonl(out_dir / "train_groups.jsonl", train_groups)
        _write_jsonl(out_dir / "val_groups.jsonl", val_groups)

    for sname, srows in test_suites.items():
        _write_jsonl(out_dir / f"test_{sname}.jsonl", srows)

    stats = {
        "mode": args.mode,
        "train": _summarize_groups(train_groups) if train_groups else {"n_groups": 0},
        "val": _summarize_groups(val_groups) if val_groups else {"n_groups": 0},
        "tests": {k: len(v) for k, v in test_suites.items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[data_v2] DONE:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
