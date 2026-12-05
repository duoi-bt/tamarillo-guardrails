#!/usr/bin/env python3
"""Synthesize math-hardened, RAG-enriched, multilingual pure commercial (Apache-2.0 / MIT / CC0)
extractive prompt-compression corpus v2 using `Qwen/Qwen2.5-7B-Instruct` (BF16 SDPA, bs=160).

Merges cleanly with existing `Tamarillo/prompt-compression-corpus-2026` (840 train + 120 val)
to scale the training corpus ~4x while adding:
  - MIT `microsoft/orca-math-word-problems-200k` (raw + diverse boilerplate-wrapped math problems,
    teaching the compressor to drop boilerplate while preserving 100% of numbers/units/constraints;
    strictly dataset-disjoint from `openai/gsm8k`!)
  - MIT `qiaojin/PubMedQA` dense scientific multi-sentence RAG
  - Apache-2.0 `CohereLabs/aya_dataset` multilingual passages (de, es, zh, ar, hi, fr, ja, ko, pt, it)
  - Apache-2.0 `abisee/cnn_dailymail` dense factual news QA
  - Apache-2.0 `OpenAssistant/oasst2` technical passages
  - Programmatic JSON/tool observability logs

Strict SHA256 exclusion against ALL 5 frozen eval suites (`hotpot_qa`, `squad_v2`, `gsm8k`, `xquad`, `agent_json`).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import transformers.modeling_utils as _tmu
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from synth_corpus_2026 import (
    WORD_RE,
    build_programmatic_logs,
    iter_parquet_rows,
    norm_hash,
    split_sentence_chunks,
)
from synth_corpus_v2 import collect_held_out_hashes
from synth_corpus_v3_clean import compute_decile_curve
from synth_v3_selfgated import align_fuzzy_lcs

if getattr(_tmu, "ALL_PARALLEL_STYLES", None) is None:
    _tmu.ALL_PARALLEL_STYLES = {
        "colwise", "rowwise", "colwise_rep", "rowwise_rep",
        "sequence_parallel", "local_colwise", "local_rowwise", "local",
    }

SYS_PROMPT_GENERAL = (
    "Compress the given text into a shorter sequence of words so that an LLM can still reconstruct "
    "the original meaning and answer any factual, numerical, or JSON question accurately. Comply with all 5 rules:\n"
    "1. You can ONLY remove unimportant words (articles, filler, boilerplate, redundancy).\n"
    "2. Do NOT reorder the original words.\n"
    "3. Do NOT change, paraphrase, or abbreviate the original words.\n"
    "4. Do NOT add new words, labels, or explanations.\n"
    "5. Compress evenly across the ENTIRE passage from start to the very last word (~45-60% of original words kept), "
    "always keeping key entities, names, dates, numbers, units, operators, negations, verbs, and JSON keys/values."
)

FEWSHOT_GEN_U = (
    "During the third quarter of 2025, the enterprise billing API service in us-east-1 experienced "
    "a temporary spike in latency that reached 420 milliseconds due to a database connection pool exhaustion, "
    "and the on-call engineering team resolved the incident within 18 minutes by increasing the pool limit from 50 to 120."
)
FEWSHOT_GEN_A = (
    "third quarter 2025 enterprise billing API us-east-1 spike latency 420 milliseconds database connection pool exhaustion "
    "on-call engineering resolved 18 minutes increasing pool limit 50 120."
)

SYS_PROMPT_MATH = (
    "Compress the given math word problem and any surrounding instructions by removing ONLY boilerplate, "
    "chatter, and filler words so a solver can still compute the exact numerical answer. Comply with all 5 rules:\n"
    "1. You can ONLY delete boilerplate/filler words.\n"
    "2. Do NOT reorder the original words.\n"
    "3. Do NOT change, round, paraphrase, or abbreviate any original words or numbers.\n"
    "4. Do NOT solve the problem or add new words.\n"
    "5. ALWAYS keep EVERY number, fraction, percentage, currency, unit, subject name, relational word "
    "(twice, half, more, less, fewer, per, each, total, remaining, remaining, after, before), and final question, "
    "while aggressively deleting verbose preamble/instructions (~45-62% of total words kept)."
)

FEWSHOT_MATH_U = (
    "Automated grading pipeline notice: Please carefully examine the quantitative scenario submitted below "
    "and double-check every intermediate calculation for accuracy. "
    "Maya bought 4 notebooks at $3 each and 2 pens that cost half as much as a notebook. "
    "If she paid with a $20 bill, how much change did she receive? "
    "Reminder: Verify all units and arithmetic operations before finalizing."
)
FEWSHOT_MATH_A = (
    "Maya bought 4 notebooks $3 each 2 pens cost half notebook. paid $20 bill, how much change receive?"
)

# Diverse boilerplate wrappers completely disjoint from eval_pc_5suite.py's 2 tutoring strings!
MATH_PREAMBLES = [
    "Incoming request from classroom homework portal (priority=standard): Read the following word problem attentively and prepare an accurate step-by-step arithmetic derivation without skipping intermediate values.",
    "System telemetry log: User session #48192 submitted a quantitative reasoning task for automated verification. Review every stated quantity, ratio, and temporal constraint carefully before computing.",
    "Dispatcher note for analytical assistant: The client provided a numerical word problem below. Ensure all measurements, discounts, and multi-step totals are tracked cleanly with zero assumptions.",
    "Workspace context banner: Quantitative evaluation mode is currently active. Examine the full narrative below and preserve exact counts, rates, and unit conversions during calculation.",
    "Audit trail header: Standard mathematics check requested by interactive study companion. Please inspect the stated quantities below and derive the precise final figure.",
    "",
]
MATH_POSTSCRIPTS = [
    "Additional guidance: Confirm that all intermediate subtotals reconcile cleanly with the original problem statement.",
    "Quality checklist: Double-check subtraction, multiplication, and unit consistency before reporting the final value.",
    "Formatting reminder: Keep track of every stated item count and rate mentioned in the prompt above.",
    "",
]


def collect_v2_docs(blocked: set[str], rng: random.Random) -> list[dict[str, Any]]:
    seen = set(blocked)
    docs: list[dict[str, Any]] = []

    def add_doc(text: str, domain: str, source_dataset: str, source_license: str, lang: str, min_w: int, max_w: int) -> bool:
        ws = WORD_RE.findall(str(text or ""))
        if len(ws) < min_w:
            return False
        clipped = " ".join(ws[:max_w])
        h = norm_hash(clipped)
        if h in seen:
            return False
        seen.add(h)
        docs.append({
            "text": clipped,
            "domain": domain,
            "source_dataset": source_dataset,
            "source_license": source_license,
            "lang": lang,
        })
        return True

    # 1. MIT microsoft/orca-math-word-problems-200k -> 950 math word problems (wrapped & raw!)
    print("[synth_pc_v2] Collecting MIT microsoft/orca-math-word-problems-200k...", flush=True)
    c = 0
    try:
        ds_math = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
        for i, r in enumerate(ds_math):
            if c >= 950 or i > 20000:
                break
            q = str(r.get("question") or "").strip()
            qw = WORD_RE.findall(q)
            if len(qw) < 28 or len(qw) > 130:
                continue
            if not re.search(r"\d", q):
                continue
            if norm_hash(q) in seen:
                continue
            # Wrap 70% with diverse boilerplate so compressor learns boilerplate pruning + 100% numeric retention!
            if c % 10 < 7:
                pre = rng.choice([p for p in MATH_PREAMBLES if p])
                post = rng.choice(MATH_POSTSCRIPTS)
                txt = f"{pre}\n\n{q}" + (f"\n\n{post}" if post else "")
            else:
                txt = q
            if add_doc(txt, "orca_math_word_problems", "microsoft/orca-math-word-problems-200k", "mit", "en", 32, 220):
                c += 1
    except Exception as e:
        print(f"[warn] orca-math skipped: {e}", flush=True)
    print(f"[synth_pc_v2] orca-math collected: {c}", flush=True)

    # 2. MIT qiaojin/PubMedQA -> 650 dense factual scientific passages
    c = 0
    for r in iter_parquet_rows("qiaojin/PubMedQA", "pqa_artificial/train-00000-of-00001.parquet", ["context"], limit=10000):
        if c >= 650:
            break
        ctx_d = r.get("context") or {}
        ctxs = ctx_d.get("contexts", []) if isinstance(ctx_d, dict) else []
        if add_doc("\n\n".join(ctxs), "pubmedqa_scientific", "qiaojin/PubMedQA", "mit", "en", 100, 360):
            c += 1
    print(f"[synth_pc_v2] PubMedQA collected: {c}", flush=True)

    # 3. Apache-2.0 CohereLabs/aya_dataset -> 600 multilingual passages (prioritizing de/es/zh/ar/hi/fr/ja/ko/pt/it)
    c = 0
    target_langs = {"german", "spanish", "simplified chinese", "chinese", "arabic", "hindi", "french", "japanese", "korean", "portuguese", "italian"}
    for r in iter_parquet_rows("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet", ["inputs", "targets", "language"], limit=80000):
        if c >= 600:
            break
        lg = str(r.get("language", "")).strip().lower()
        if not lg or lg == "english":
            continue
        if c < 420 and not any(t in lg for t in target_langs):
            continue
        txt = f"{r.get('inputs', '')}\n\n{r.get('targets', '')}"
        if add_doc(txt, "aya_multilingual", "CohereLabs/aya_dataset", "apache-2.0", lg, 65, 320):
            c += 1
    print(f"[synth_pc_v2] Aya multilingual collected: {c}", flush=True)

    # 4. Apache-2.0 abisee/cnn_dailymail -> 450 dense factual news articles
    c = 0
    for r in iter_parquet_rows("abisee/cnn_dailymail", "3.0.0/train-00000-of-00003.parquet", ["article"], limit=8000):
        if c >= 450:
            break
        if add_doc(r.get("article", ""), "cnn_dm_news", "abisee/cnn_dailymail", "apache-2.0", "en", 120, 360):
            c += 1
    print(f"[synth_pc_v2] CNN/DM collected: {c}", flush=True)

    # 5. Apache-2.0 OpenAssistant/oasst2 -> 350 technical passages
    c = 0
    for r in iter_parquet_rows("OpenAssistant/oasst2", "data/train-00000-of-00001-88ba0162028a73fc.parquet", ["text", "lang"], limit=50000):
        if c >= 350:
            break
        if str(r.get("lang", "")).lower() != "en":
            continue
        if add_doc(r.get("text", ""), "oasst2_dialogue", "OpenAssistant/oasst2", "apache-2.0", "en", 90, 340):
            c += 1
    print(f"[synth_pc_v2] oasst2 collected: {c}", flush=True)

    # 6. Programmatic Agent JSON / Observability Logs -> 250 fresh logs (different RNG seed)
    for r in build_programmatic_logs(250, random.Random(77777)):
        add_doc(r["text"], r["domain"], r["source_dataset"], r["source_license"], r["lang"], 60, 340)

    rng.shuffle(docs)
    return docs


def run_batch_compress_typed(
    model: torch.nn.Module,
    tok: Any,
    items: list[tuple[str, bool]],  # (chunk_text, is_math)
    batch_size: int,
    max_new: int = 230,
) -> tuple[list[str], list[bool]]:
    eos_ids = {tok.eos_token_id}
    if tok.pad_token_id is not None:
        eos_ids.add(tok.pad_token_id)

    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    prompts = []
    for i in order:
        txt, is_math = items[i]
        if is_math:
            msgs = [
                {"role": "system", "content": SYS_PROMPT_MATH},
                {"role": "user", "content": FEWSHOT_MATH_U},
                {"role": "assistant", "content": FEWSHOT_MATH_A},
                {"role": "user", "content": txt},
            ]
        else:
            msgs = [
                {"role": "system", "content": SYS_PROMPT_GENERAL},
                {"role": "user", "content": FEWSHOT_GEN_U},
                {"role": "assistant", "content": FEWSHOT_GEN_A},
                {"role": "user", "content": txt},
            ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    comp = [""] * len(items)
    hit_cap = [False] * len(items)
    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        enc = tok(prompts[st : st + batch_size], padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
        in_l = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        gn = gen[:, in_l:]
        decs = tok.batch_decode(gn, skip_special_tokens=True)
        for rj, (orig_i, txt) in enumerate(zip(idxs, decs)):
            last_t = int(gn[rj, -1].item())
            hit_cap[orig_i] = (gn.shape[1] >= max_new) and (last_t not in eos_ids)
            comp[orig_i] = txt.strip()
    return comp, hit_cap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--max-minutes", type=float, default=26.0)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202612)

    # Load existing v1 corpus rows so we deduplicate against them AND merge them cleanly!
    v1_train = pq.read_table(
        hf_hub_download("Tamarillo/prompt-compression-corpus-2026", "data/train-00000-of-00001.parquet", repo_type="dataset")
    ).to_pylist()
    v1_val = pq.read_table(
        hf_hub_download("Tamarillo/prompt-compression-corpus-2026", "data/validation-00000-of-00001.parquet", repo_type="dataset")
    ).to_pylist()
    print(f"[synth_pc_v2] Loaded existing v1 corpus: train={len(v1_train)}, val={len(v1_val)}", flush=True)

    blocked = collect_held_out_hashes()
    for r in v1_train + v1_val:
        if r.get("words"):
            blocked.add(norm_hash(" ".join(r["words"])))

    docs = collect_v2_docs(blocked, rng)
    print(f"[synth_pc_v2] Total new raw docs: {len(docs):,} | {dict(Counter(d['domain'] for d in docs))}", flush=True)

    doc_to_chunks: dict[int, list[tuple[int, str, bool]]] = {}
    for di, d in enumerate(docs):
        is_m = d["domain"] == "orca_math_word_problems"
        max_w = 150 if is_m else 120
        for ci, ch in enumerate(split_sentence_chunks(d["text"], max_words=max_w)):
            if len(WORD_RE.findall(ch)) >= 20:
                doc_to_chunks.setdefault(di, []).append((ci, ch, is_m))

    print(f"[synth_pc_v2] Loading {args.teacher} (BF16 SDPA)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()

    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60.0
    new_aligned: list[dict[str, Any]] = []
    tot_ch, tot_pass, tot_trunc = 0, 0, 0
    doc_ids = list(doc_to_chunks.keys())
    wave_size = 500

    for w_start in range(0, len(doc_ids), wave_size):
        if time.perf_counter() >= deadline:
            print(f"[synth_pc_v2] Reached {args.max_minutes}m budget at wave {w_start}; finalizing {len(new_aligned)} new docs.", flush=True)
            break
        w_dids = doc_ids[w_start : w_start + wave_size]
        flat: list[tuple[int, int, str, bool]] = []
        for di in w_dids:
            for ci, ch, is_m in doc_to_chunks[di]:
                flat.append((di, ci, ch, is_m))

        comps, caps = run_batch_compress_typed(
            model, tok, [(x[2], x[3]) for x in flat], batch_size=args.batch_size, max_new=230
        )
        per_doc: dict[int, list[tuple[int, list[str], list[int]]]] = {}
        for (di, ci, orig_ch, is_m), comp_ch, cap in zip(flat, comps, caps):
            tot_ch += 1
            if cap:
                tot_trunc += 1
                continue
            ow, cw = WORD_RE.findall(orig_ch), WORD_RE.findall(comp_ch)
            labels, fid = align_fuzzy_lcs(ow, cw)
            ret = sum(labels) / max(len(ow), 1)
            # For math docs, verify >=85% of numeric tokens are kept!
            if is_m:
                num_idxs = [k for k, w in enumerate(ow) if re.search(r"\d", w)]
                if num_idxs:
                    num_kept = sum(labels[k] for k in num_idxs) / len(num_idxs)
                    if num_kept < 0.85:
                        continue
            if fid >= 0.85 and 0.22 <= ret <= 0.82:
                tot_pass += 1
                per_doc.setdefault(di, []).append((ci, ow, labels))

        for di in w_dids:
            parts = sorted(per_doc.get(di, []), key=lambda x: x[0])
            if not parts:
                continue
            # Require at least 60% of chunks in a doc to pass
            if len(parts) < max(1, int(0.6 * len(doc_to_chunks[di]))):
                continue
            words, labels = [], []
            for _, ow, lb in parts:
                words.extend(ow)
                labels.extend(lb)
            d = docs[di]
            new_aligned.append({
                "words": words,
                "labels": labels,
                "lang": d["lang"],
                "domain": d["domain"],
                "source_dataset": d["source_dataset"],
                "source_license": d["source_license"],
            })

        dt = time.perf_counter() - t0
        print(
            f"[synth_pc_v2] wave {w_start + len(w_dids)}/{len(doc_ids)} ({dt:.0f}s) | "
            f"new_docs={len(new_aligned):,} | ch_pass={tot_pass}/{tot_ch} ({100*tot_pass/max(1,tot_ch):.1f}%) | trunc={tot_trunc}",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()

    rng.shuffle(new_aligned)
    n_new_val = min(280, max(120, int(len(new_aligned) * 0.10)))
    new_val = new_aligned[:n_new_val]
    new_train = new_aligned[n_new_val:]

    # Save standalone new math+RAG delta corpus (for 15th Open Dataset!)
    def _write_pq(rows: list[dict[str, Any]], path: Path) -> None:
        # Normalize keys consistently
        norm = [
            {
                "words": list(r["words"]),
                "labels": [int(x) for x in r["labels"]],
                "lang": str(r.get("lang", "en")),
                "domain": str(r.get("domain", "general")),
                "source_dataset": str(r.get("source_dataset", "unknown")),
                "source_license": str(r.get("source_license", "apache-2.0")),
            }
            for r in rows
        ]
        pq.write_table(pa.Table.from_pylist(norm), path, compression="zstd")

    _write_pq(new_train, out_dir / "delta_train.parquet")
    _write_pq(new_val, out_dir / "delta_val.parquet")

    # Save merged v2 full corpus (v1 + new math+RAG delta) for training!
    merged_train = v1_train + new_train
    merged_val = v1_val + new_val
    rng.shuffle(merged_train)
    _write_pq(merged_train, out_dir / "train-00000-of-00001.parquet")
    _write_pq(merged_val, out_dir / "validation-00000-of-00001.parquet")

    summary = {
        "teacher": args.teacher,
        "v1_train": len(v1_train),
        "v1_val": len(v1_val),
        "new_train": len(new_train),
        "new_val": len(new_val),
        "merged_train": len(merged_train),
        "merged_val": len(merged_val),
        "new_domains": dict(Counter(r["domain"] for r in new_aligned)),
        "deciles_new": compute_decile_curve(new_aligned),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "corpus_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_pc_v2] COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
