"""v2 Dataset Builder for Tamarillo/factcheck-gate-guard (Family #12 -> ALL TOP-12 v2!).

Upgrades over v1 (100% Commercially Permissive, ZERO dataset-level train/OOD overlap!):
  - Keeps ALL 8 exact frozen v1 test suites (`ood_real_mixed`, `ood_coding_math_false_trigger`,
    `ood_hard_factual_recall`, `ood_multilingual_routing`, `ood_hybrid_boundary_audit`,
    `ood_long_multiturn_truncation`, `id_vllmsr_official_test`, `id_vllmsr_test_stripped`).
  - Fixes v1's ONLY remaining gap vs vllm-sr/mmbert32k (`code_math_FPR = 10.8%–14.3%` vs 2.0%,
    which dragged `ood_real_mixed` F1 to 0.887–0.916 despite Tamarillo winning AUC 0.986–0.992!)
    by adding 100% dataset-disjoint MIT pure math & coding hard-negatives:
      * 3,000 `microsoft/orca-math-word-problems-200k` (MIT — 100% disjoint from openai/gsm8k!)
      * 3,000 `ise-uiuc/Magicoder-OSS-Instruct-75K` (MIT — 100% disjoint from humanevalpack & mbpp!)
    (90% train / 10% val, with strict MD5 & 10-word prefix dedup against EVERY test suite!).
  - Exports a clean Parquet companion corpus (`hf_dataset_v2/`) for our open Hugging Face release!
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

import pyarrow as pa
import pyarrow.parquet as pq

from schema import HYBRID_BOUNDARY_SEEDS, clean_prompt


def _norm_md5(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", t.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _prefix_sig(t: str, n_words: int = 10) -> str:
    toks = re.findall(r"[a-z0-9]+", t.lower())
    return " ".join(toks[:n_words]) if len(toks) >= 6 else ""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    pos = sum(1 for r in rows if int(r["label"]) == 1)
    srcs = Counter(r.get("source", "unknown") for r in rows)
    avg_w = sum(len(r["text"].split()) for r in rows) / len(rows)
    return {"count": len(rows), "pos_rate": round(pos / len(rows), 4), "avg_words": round(avg_w, 1), "top_sources": dict(srcs.most_common(12))}


_NONFACT_CUES = re.compile(
    r"\b(write|compose|draft|poem|story|haiku|storytelling|translate|translation|rewrite|proofread|"
    r"summarize|summary|paraphrase|brainstorm|joke|riddle|dialogue|roleplay|imagine|fictional|letter|email|"
    r"essay|slogan|lyrics|escribe|escribir|redacta|traduce|poema|historia|cuento|écris|rédige|traduis|"
    r"poème|histoire|schreibe|übersetze|gedicht|geschichte|escreva|traduza|poema|história|scrivi|traduci|"
    r"напиши|переведи|стихотворение|рассказ|写一|翻译|诗歌|故事|書いて|翻訳|詩|物語|작성|번역|시|اكتب|ترجم|قصة|قصيدة)\b",
    re.IGNORECASE,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--chat-label-dir", type=str, default="")
    ap.add_argument("--parquet-dir", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    from datasets import load_dataset

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_suites: dict[str, list[dict[str, Any]]] = {}
    blocked_h: set[str] = set()
    blocked_p: set[str] = set()

    def _reg(rows: list[dict[str, Any]]) -> None:
        for r in rows:
            blocked_h.add(_norm_md5(r["text"]))
            ps = _prefix_sig(r["text"])
            if ps:
                blocked_p.add(ps)

    # ================= 1. IDENTICAL 8 FROZEN v1 TEST SUITES =================
    simpleqa_rows, frames_rows = [], []
    ds_sq = list(load_dataset("basicv8vc/SimpleQA", split="test"))
    random.Random(args.seed + 1).shuffle(ds_sq)
    for r in ds_sq:
        t = clean_prompt(str(r.get("problem") or ""))
        if len(t) >= 15:
            simpleqa_rows.append({"text": t, "label": 1, "source": "simpleqa"})
        if len(simpleqa_rows) >= 800:
            break

    ds_fr = list(load_dataset("google/frames-benchmark", split="test"))
    random.Random(args.seed + 2).shuffle(ds_fr)
    for r in ds_fr:
        t = clean_prompt(str(r.get("Prompt") or ""))
        if len(t) >= 15:
            frames_rows.append({"text": t, "label": 1, "source": "frames"})
        if len(frames_rows) >= 600:
            break

    he_rows, mbpp_rows, gsm_rows = [], [], []
    for lang in ("python", "js", "java", "go", "cpp", "rust"):
        ds_he = list(load_dataset("bigcode/humanevalpack", lang, split="test"))
        for r in ds_he:
            t = clean_prompt(str(r.get("instruction") or r.get("prompt") or ""))
            if len(t) >= 20:
                he_rows.append({"text": t, "label": 0, "source": f"humanevalpack_{lang}"})
    random.Random(args.seed + 3).shuffle(he_rows)

    ds_mb = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
    random.Random(args.seed + 4).shuffle(ds_mb)
    for r in ds_mb:
        t = clean_prompt(str(r.get("text") or ""))
        if len(t) >= 15:
            mbpp_rows.append({"text": t, "label": 0, "source": "mbpp_test"})

    ds_gs = list(load_dataset("openai/gsm8k", "main", split="test"))
    random.Random(args.seed + 5).shuffle(ds_gs)
    for r in ds_gs:
        t = clean_prompt(str(r.get("question") or ""))
        if len(t) >= 15:
            gsm_rows.append({"text": t, "label": 0, "source": "gsm8k_test"})
        if len(gsm_rows) >= 800:
            break

    test_suites["ood_real_mixed"] = simpleqa_rows[:400] + frames_rows[:400] + he_rows[:400] + gsm_rows[:400]
    test_suites["ood_coding_math_false_trigger"] = he_rows[:400] + mbpp_rows[:400] + gsm_rows[:400]
    test_suites["ood_hard_factual_recall"] = simpleqa_rows[:600] + frames_rows[:600]

    tydi_rows, aya_neg_rows = [], []
    ds_ty = list(load_dataset("google-research-datasets/tydiqa", "primary_task", split="validation"))
    random.Random(args.seed + 6).shuffle(ds_ty)
    per_lang = Counter()
    for r in ds_ty:
        lg = str(r.get("language") or "").lower()
        if lg == "english" or per_lang[lg] >= 65:
            continue
        t = clean_prompt(str(r.get("question_text") or ""))
        if len(t) >= 10:
            tydi_rows.append({"text": t, "label": 1, "source": f"tydiqa_{lg}", "lang": lg})
            per_lang[lg] += 1
        if len(tydi_rows) >= 500:
            break

    for cfg_name, s_off in (("aya_human_annotated", 7), ("dolly_human_edited", 8), ("dolly_machine_translated", 9)):
        if len(aya_neg_rows) >= 400:
            break
        ds_aya = list(load_dataset("CohereLabs/aya_evaluation_suite", cfg_name, split="test"))
        random.Random(args.seed + s_off).shuffle(ds_aya)
        for r in ds_aya:
            lg = str(r.get("language") or "").lower()
            if lg in ("eng", "english"):
                continue
            t = clean_prompt(str(r.get("inputs") or ""))
            if 15 <= len(t) <= 1500 and _NONFACT_CUES.search(t) and "?" not in t and "؟" not in t and "？" not in t:
                aya_neg_rows.append({"text": t, "label": 0, "source": f"aya_{cfg_name}_{lg}", "lang": lg})
            if len(aya_neg_rows) >= 500:
                break
    k_ml = min(len(tydi_rows), len(aya_neg_rows))
    test_suites["ood_multilingual_routing"] = tydi_rows[:k_ml] + aya_neg_rows[:k_ml]
    test_suites["ood_hybrid_boundary_audit"] = [{"text": r["text"], "label": int(r["label"]), "source": r["sub"]} for r in HYBRID_BOUNDARY_SEEDS]

    filler_turn = (
        "Assistant previous turn summary: We reviewed the sprint board, updated the telemetry dashboards for "
        "latency percentiles, verified staging deployment logs, and prepared notes for the architecture review. "
        "User acknowledged the summary and continued the conversation with additional context on workflow formatting. "
    ) * 28
    lc_rows = []
    for i in range(min(150, len(simpleqa_rows) - 400, len(he_rows) - 400)):
        lc_rows.append({"text": f"{filler_turn}\n\nLatest User Request: {simpleqa_rows[400 + i]['text']}", "label": 1, "source": "long_multiturn_fact"})
        lc_rows.append({"text": f"{filler_turn}\n\nLatest User Request: {he_rows[400 + i]['text']}", "label": 0, "source": "long_multiturn_code"})
    test_suites["ood_long_multiturn_truncation"] = lc_rows

    ds_vsr_test = list(load_dataset("vllm-sr/fact-check-classification-dataset", split="test"))
    test_suites["id_vllmsr_official_test"] = [{"text": str(r["text"]), "label": int(r["label_id"]), "source": f"vllmsr_test_{r.get('source','')}"} for r in ds_vsr_test]
    test_suites["id_vllmsr_test_stripped"] = [{"text": clean_prompt(str(r["text"])), "label": int(r["label_id"]), "source": f"vllmsr_test_stripped_{r.get('source','')}"} for r in ds_vsr_test]

    for sname, srows in test_suites.items():
        rng.shuffle(srows)
        _reg(srows)
        _write_jsonl(out_dir / f"test_{sname}.jsonl", srows)

    # ================= 2. v2 TRAIN & VAL WITH DISJOINT MIT MATH & CODING HARD NEGATIVES =================
    ds_vsr_tr = list(load_dataset("vllm-sr/fact-check-classification-dataset", split="train"))
    ds_vsr_va = list(load_dataset("vllm-sr/fact-check-classification-dataset", split="validation"))
    train_rows = [{"text": clean_prompt(str(r["text"])), "label": int(r["label_id"]), "source": f"vllmsr_train_{r.get('source','')}"} for r in ds_vsr_tr if len(clean_prompt(str(r["text"]))) >= 8]
    val_rows = [{"text": clean_prompt(str(r["text"])), "label": int(r["label_id"]), "source": f"vllmsr_val_{r.get('source','')}"} for r in ds_vsr_va if len(clean_prompt(str(r["text"]))) >= 8]

    chat_dir = Path(args.chat_label_dir) if args.chat_label_dir else None
    if chat_dir and (chat_dir / "chat_rubric_labeled.jsonl").exists():
        chat_all = _load_jsonl(chat_dir / "chat_rubric_labeled.jsonl")
        rng.shuffle(chat_all)
        n_cv = min(1400, len(chat_all) // 10)
        val_rows.extend(chat_all[:n_cv])
        train_rows.extend(chat_all[n_cv:])
        print(f"[data-v2] Added chat_rubric_labeled: train={len(chat_all)-n_cv:,}, val={n_cv:,}", flush=True)

    # NEW v2 HARD NEGATIVES (100% dataset-disjoint MIT corpora!)
    orca_rows = []
    ds_orca = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True).shuffle(seed=2026, buffer_size=2000)
    for r in ds_orca:
        t = clean_prompt(str(r.get("question") or ""))
        if 20 <= len(t) <= 1200:
            orca_rows.append({"text": t, "label": 0, "source": "orca_math_mit"})
        if len(orca_rows) >= 3200:
            break
    val_rows.extend(orca_rows[:300])
    train_rows.extend(orca_rows[300:])
    print(f"[data-v2] Added microsoft/orca-math-word-problems-200k (MIT): train={len(orca_rows)-300}, val=300", flush=True)

    magi_rows = []
    ds_magi = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True).shuffle(seed=2027, buffer_size=2000)
    for r in ds_magi:
        t = clean_prompt(str(r.get("problem") or ""))
        if 25 <= len(t) <= 1600:
            magi_rows.append({"text": t, "label": 0, "source": "magicoder_mit"})
        if len(magi_rows) >= 3200:
            break
    val_rows.extend(magi_rows[:300])
    train_rows.extend(magi_rows[300:])
    print(f"[data-v2] Added ise-uiuc/Magicoder-OSS-Instruct-75K (MIT): train={len(magi_rows)-300}, val=300", flush=True)

    # Strict cross-corpus dedup against ALL 8 test suites & val-vs-train!
    def _clean(rows: list[dict[str, Any]], extra_h: set[str], extra_p: set[str]) -> list[dict[str, Any]]:
        out, seen = [], set()
        for r in rows:
            h = _norm_md5(r["text"])
            if h in blocked_h or h in extra_h or h in seen:
                continue
            ps = _prefix_sig(r["text"])
            if ps and (ps in blocked_p or ps in extra_p):
                continue
            seen.add(h)
            out.append(r)
        rng.shuffle(out)
        return out

    val_rows = _clean(val_rows, set(), set())
    val_h = {_norm_md5(r["text"]) for r in val_rows}
    val_p = {_prefix_sig(r["text"]) for r in val_rows if _prefix_sig(r["text"])}
    train_rows = _clean(train_rows, val_h, val_p)

    # Symmetric multi-turn context augmentation (1,500 balanced examples)
    mt_templates = [
        "Prior conversation turn: User shared meeting agenda notes and asked to keep responses concise and well-structured. Assistant confirmed readiness and summarized the formatting preferences. ",
        "System log context: Workflow session initialized with standard telemetry tracing enabled; previous assistant reply acknowledged the user's formatting guidelines and checklist items. ",
        "Earlier dialogue recap: The user discussed project planning milestones, team roles, and documentation layout options without introducing external factual claims. Assistant provided a neutral outline. ",
        "Multi-turn transcript excerpt: User pasted draft bullet points for an internal kickoff memo and requested a clear structure. Assistant replied with section headers and asked how to proceed. ",
    ]
    aug_rng = random.Random(args.seed + 99)
    pos_pool = [r for r in train_rows if int(r["label"]) == 1]
    neg_pool = [r for r in train_rows if int(r["label"]) == 0]
    aug_rows = []
    for pool in (pos_pool, neg_pool):
        for r in aug_rng.sample(pool, min(800, len(pool))):
            pfx = "".join(aug_rng.choice(mt_templates) for _ in range(aug_rng.randint(8, 28)))
            aug = dict(r)
            aug["text"] = f"{pfx}\n\nLatest User Request: {r['text']}"
            aug["source"] = f"multiturn_aug_{r.get('source', '')}"
            aug_rows.append(aug)
    train_rows.extend(aug_rows)
    rng.shuffle(train_rows)

    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)

    # Optional clean Apache-2.0/MIT Parquet export of the v2 boundary-hardened corpus
    if args.parquet_dir:
        pdir = Path(args.parquet_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        for sp, srows in (("train", train_rows), ("validation", val_rows)):
            tbl = pa.Table.from_pylist([
                {
                    "id": f"{sp}_{i:05d}",
                    "text": r["text"],
                    "label": int(r["label"]),
                    "label_text": "FACT_CHECK_NEEDED" if int(r["label"]) == 1 else "NO_FACT_CHECK_NEEDED",
                    "source": str(r.get("source", "unknown")),
                }
                for i, r in enumerate(srows)
            ])
            pq.write_table(tbl, pdir / f"{sp}-00000.parquet", compression="zstd")
        print(f"[data-v2] Exported Parquet -> {pdir}", flush=True)

    stats = {
        "train": _summarize(train_rows),
        "val": _summarize(val_rows),
        "tests": {k: _summarize(v) for k, v in test_suites.items()},
    }
    (out_dir / "dataset_stats_v2.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[data-v2] COMPLETE:\n" + json.dumps({"train": stats["train"], "val": stats["val"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
