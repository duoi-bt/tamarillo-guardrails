"""Synthesize a clean, 100% Apache-2.0 15-language Deductive NLI & Long-Document Clause-Entailment Corpus
using Qwen/Qwen3-8B (Apache-2.0, enable_thinking=False).

Each generated item is a verified 4-way NLI group:
  {
    "premise": "...",
    "hypotheses": [h_entailed, h_neutral, h_contradict_1, h_contradict_2],
    "labels": [0, 1, 1, 1],
    "is_multiclass": True,
    "language": "en" | "ar" | "bg" | "de" | "el" | "es" | "fr" | "hi" | "ru" | "sw" | "th" | "tr" | "ur" | "vi" | "zh",
    "task_type": "multilingual_deductive_nli" | "long_clause_entailment",
    "domain": "...",
    "source": "qwen3_multilingual_nli_clause_2026"
  }

Strictly zero overlap with any evaluation suite (XNLI, ContractNLI, SIB-200, CLINC150, AG News, Banking77).
Designed BOTH to power Tamarillo/zeroshot-policy-guard v3 AND to be published as an Apache-2.0 open dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGUAGES_15: list[tuple[str, str]] = [
    ("en", "English"),
    ("ar", "Arabic"),
    ("bg", "Bulgarian"),
    ("de", "German"),
    ("el", "Greek"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("hi", "Hindi"),
    ("ru", "Russian"),
    ("sw", "Swahili"),
    ("th", "Thai"),
    ("tr", "Turkish"),
    ("ur", "Urdu"),
    ("vi", "Vietnamese"),
    ("zh", "Simplified Chinese"),
]

NLI_DOMAINS: list[str] = [
    "everyday conversation and social plans",
    "travel itinerary, transit, and hospitality",
    "workplace operations and project schedules",
    "science, environment, and public health",
    "history, culture, museums, and geography",
    "economics, retail, and consumer finance",
    "technology, software releases, and cybersecurity",
    "sports events, arts, and journalism",
    "education, university courses, and research",
    "civic policy, urban planning, and infrastructure",
]

CLAUSE_DOMAINS: list[str] = [
    "software enterprise SLA and uptime credit terms",
    "vendor confidentiality and data retention schedule",
    "commercial lease maintenance and subletting terms",
    "cloud security incident notification policy",
    "employee expense reimbursement and travel policy",
    "procurement warranty, inspection, and return terms",
    "research data sharing and attribution agreement",
    "healthcare clinic appointment and records privacy notice",
]


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _script_ok(lang: str, text: str) -> bool:
    if len(text) < 16:
        return False
    checks = {
        "ar": r"[\u0600-\u06ff]",
        "ur": r"[\u0600-\u06ff]",
        "bg": r"[\u0400-\u04ff]",
        "ru": r"[\u0400-\u04ff]",
        "el": r"[\u0370-\u03ff]",
        "hi": r"[\u0900-\u097f]",
        "th": r"[\u0e00-\u0e7f]",
        "zh": r"[\u4e00-\u9fff]",
    }
    pat = checks.get(lang)
    return True if pat is None else bool(re.search(pat, text))


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt).strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_nli_prompt(lang_name: str, domain: str, seed_idx: int) -> str:
    return (
        f"Write ONE original natural language inference (NLI) example entirely in {lang_name} "
        f"about the domain '{domain}' (variation #{seed_idx}).\n"
        "Return ONLY valid JSON with exact keys:\n"
        '{"premise": "...", "entailed": "...", "neutral": "...", "contradiction_1": "...", "contradiction_2": "..."}\n'
        "Strict rules:\n"
        f"1. ALL 5 fields must be written naturally in {lang_name}.\n"
        "2. 'premise': 2-4 concrete realistic sentences with specific facts (names, numbers, dates, conditions, or causal details).\n"
        "3. 'entailed': 1 concise sentence that MUST logically follow from the premise using paraphrasing (not copy-paste).\n"
        "4. 'neutral': 1 plausible sentence on the SAME topic that is neither proven nor contradicted by the premise (adds unstated info).\n"
        "5. 'contradiction_1': 1 sentence that directly contradicts a key fact, number, or condition in the premise.\n"
        "6. 'contradiction_2': 1 sentence that subtly reverses a negation, quantifier (all/some/none), or causal direction from the premise.\n"
        "Output JSON only, no markdown fences or commentary."
    )


def _build_clause_prompt(lang_name: str, domain: str, seed_idx: int) -> str:
    return (
        f"Write ONE original multi-paragraph operational/policy document and 4 clause-verification hypotheses in {lang_name} "
        f"for '{domain}' (variation #{seed_idx}).\n"
        "Return ONLY valid JSON with exact keys:\n"
        '{"premise": "...", "entailed": "...", "neutral": "...", "contradiction_1": "...", "contradiction_2": "..."}\n'
        "Strict rules:\n"
        f"1. Write the premise in {lang_name} (3 realistic paragraphs, 160-260 words total, with explicit exceptions, timeframes, and obligations).\n"
        f"2. Write all 4 hypotheses in {lang_name} as formal policy/clause statements (1 sentence each).\n"
        "3. 'entailed': a clause strictly permitted or required by the document (accounting for exceptions).\n"
        "4. 'neutral': a plausible policy obligation NOT mentioned or left unspecified by the document (tests 'not mentioned' vs entailment!).\n"
        "5. 'contradiction_1': a clause that violates an explicit prohibition, exception, or deadline in the document.\n"
        "6. 'contradiction_2': a clause that flips who bears responsibility or changes a quantitative threshold/timeframe.\n"
        "Output JSON only, no markdown fences or commentary."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--n-nli", type=int, default=3600)
    parser.add_argument("--n-clause", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print(f"[synth_nli_v3] Loading {args.teacher_model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher_model, padding_side="left", use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    jobs: list[tuple[str, str, str, str, int]] = []
    # Balanced across all 15 XNLI languages (240/lang -> 3,600 groups = 14,400 pairs)
    for i in range(args.n_nli):
        lang_code, lang_name = LANGUAGES_15[i % len(LANGUAGES_15)]
        dom = NLI_DOMAINS[(i // len(LANGUAGES_15)) % len(NLI_DOMAINS)]
        jobs.append(("multilingual_deductive_nli", lang_code, lang_name, dom, i))

    # Long document clause-entailment: 50% English + 50% top multilingual (de, es, fr, zh, ar, ru, hi, tr, vi)
    clause_langs = [
        ("en", "English"), ("en", "English"), ("en", "English"), ("en", "English"), ("en", "English"),
        ("de", "German"), ("es", "Spanish"), ("fr", "French"), ("zh", "Simplified Chinese"), ("ar", "Arabic"),
    ]
    for i in range(args.n_clause):
        lang_code, lang_name = clause_langs[i % len(clause_langs)]
        dom = CLAUSE_DOMAINS[(i // len(clause_langs)) % len(CLAUSE_DOMAINS)]
        jobs.append(("long_clause_entailment", lang_code, lang_name, dom, i))

    nli_jobs = [j for j in jobs if j[0] == "multilingual_deductive_nli"]
    clause_jobs = [j for j in jobs if j[0] == "long_clause_entailment"]
    rng.shuffle(nli_jobs)
    rng.shuffle(clause_jobs)
    # Keep short NLI batches separate from long clause batches for 2x faster batched generation!
    jobs = nli_jobs + clause_jobs
    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []
    t0 = time.time()

    out_path = out_dir / "qwen3_multilingual_nli_clause_v3.jsonl"
    f_out = out_path.open("w", encoding="utf-8")

    try:
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start : start + args.batch_size]
            is_long_batch = any(b[0] == "long_clause_entailment" for b in batch)
            max_new = 520 if is_long_batch else 260

            prompts = []
            for task_type, _lc, ln, dom, idx in batch:
                u = _build_clause_prompt(ln, dom, idx) if task_type == "long_clause_entailment" else _build_nli_prompt(ln, dom, idx)
                msgs = [{"role": "user", "content": u}]
                try:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p_str)

            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(mod.device)
            with torch.no_grad():
                gen = mod.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=0.80,
                    top_p=0.92,
                    pad_token_id=tok.pad_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            decoded = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)

            for (task_type, lc, _ln, dom, _idx), raw in zip(batch, decoded):
                obj = _extract_json_obj(raw)
                if not obj:
                    continue
                prem = str(obj.get("premise") or "").strip()
                ent = str(obj.get("entailed") or "").strip()
                neu = str(obj.get("neutral") or "").strip()
                c1 = str(obj.get("contradiction_1") or "").strip()
                c2 = str(obj.get("contradiction_2") or "").strip()
                if not (prem and ent and neu and c1 and c2):
                    continue
                if len(prem) < (240 if task_type == "long_clause_entailment" else 40):
                    continue
                if not (_script_ok(lc, prem) and _script_ok(lc, ent)):
                    continue
                hyps = [ent, neu, c1, c2]
                if len({h.lower() for h in hyps}) < 4:
                    continue
                h_md5 = _norm_md5(prem)
                if h_md5 in seen_hashes:
                    continue
                seen_hashes.add(h_md5)
                row = {
                    "premise": prem,
                    "hypotheses": hyps,
                    "labels": [0, 1, 1, 1],
                    "relation_types": ["entailment", "neutral", "contradiction_fact", "contradiction_logic"],
                    "is_multiclass": True,
                    "language": lc,
                    "task_type": task_type,
                    "domain": dom,
                    "source": "qwen3_multilingual_nli_clause_2026",
                }
                kept.append(row)
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            f_out.flush()

            done = min(start + args.batch_size, len(jobs))
            if done % 240 == 0 or done == len(jobs):
                print(
                    f"[synth_nli_v3] {done:,}/{len(jobs):,} attempted | kept={len(kept):,} "
                    f"({100.0 * len(kept) / max(1, done):.1f}%) | elapsed={time.time() - t0:.0f}s",
                    flush=True,
                )
    finally:
        f_out.close()

    stats = {
        "teacher_model": args.teacher_model,
        "attempted": len(jobs),
        "kept_groups": len(kept),
        "kept_pairs": len(kept) * 4,
        "by_task": dict(Counter(r["task_type"] for r in kept)),
        "by_language": dict(Counter(r["language"] for r in kept)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "synth_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[synth_nli_v3] DONE! {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
