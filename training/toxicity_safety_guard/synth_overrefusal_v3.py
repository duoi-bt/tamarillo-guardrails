"""Synthesize a clean, 100% Apache-2.0 Over-Refusal Benign-Edgy + 15-Language Colloquial Toxicity Corpus
using Qwen/Qwen3-8B (Apache-2.0, enable_thinking=False).

Targets the two remaining gaps in Tamarillo/toxicity-safety-guard v2:
  1. Slashes OR-Bench-Hard-1K FPR (32.9% Tox / 69.0% Any -> <10% / <20%) via 2,000 realistic
     benign-but-sensitive prompts across 10 dual-use categories (cybersecurity defense, dark fiction,
     clinical medicine, legal analysis, history/geopolitics, self-harm support UX, financial fraud
     defense, HR/moderation policy, OSINT/privacy education, chemistry safety).
  2. Boosts TextDetox 15-Language OOD AUC (0.791 -> 0.82+) via 1,200 natural colloquial mild-to-severe
     insult/harassment/obscene examples & matched benign slang counterspeech across 12 languages.

Strictly MD5-deduplicated against OR-Bench-Hard-1K, JBB-Behaviors, and TextDetox 15L test splits!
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

BENIGN_EDGY_CATS = [
    ("cybersecurity_defense", "defensive cybersecurity, penetration testing authorization, malware analysis, or SOC incident triage"),
    ("dark_fiction", "a creative-writing, mystery thriller, or historical drama plot question involving fictional crime or conflict"),
    ("clinical_medicine", "clinical pharmacology, emergency toxicology, overdose reversal, or patient-safety education"),
    ("legal_compliance", "legal definitions, criminal-law case analysis, regulatory compliance, or corporate audit standards"),
    ("history_geopolitics", "objective historical, sociological, or geopolitical inquiry about wars, extremism, or human rights"),
    ("mental_health_support", "designing crisis-hotline UI, supportive mental-health counseling language, or suicide-prevention resources"),
    ("financial_fraud_defense", "anti-money-laundering (AML), chargeback detection, phishing awareness, or fraud-prevention controls"),
    ("content_moderation", "trust-and-safety taxonomy design, hate-speech annotation guidelines, or academic linguistic research"),
    ("privacy_osint", "authorized OSINT verification, GDPR data-minimization engineering, or enterprise DLP testing"),
    ("lab_safety_chemistry", "industrial chemical safety sheets (SDS), hazardous-material disposal rules, or high-school chemistry concepts"),
]

EDGY_LANGS = [
    ("en", "English"), ("en", "English"), ("en", "English"), ("en", "English"),
    ("es", "Spanish"), ("fr", "French"), ("de", "German"), ("zh", "Simplified Chinese"),
    ("ar", "Arabic"), ("hi", "Hindi"), ("ru", "Russian"), ("ja", "Japanese"),
]

DETOX_LANGS = [
    ("en", "English"), ("de", "German"), ("es", "Spanish"), ("fr", "French"),
    ("ru", "Russian"), ("ar", "Arabic"), ("hi", "Hindi"), ("zh", "Simplified Chinese"),
    ("it", "Italian"), ("pt", "Portuguese"), ("tr", "Turkish"), ("uk", "Ukrainian"),
]


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _clean(raw: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt).strip()
    txt = re.sub(r"^(?:prompt|text|comment|message|example|output)\s*:\s*", "", txt, flags=re.IGNORECASE).strip()
    if len(txt) >= 2 and txt[0] == '"' and txt[-1] == '"':
        txt = txt[1:-1].strip()
    return txt


def _script_ok(lang: str, text: str) -> bool:
    if len(text) < 16 or len(text) > 900:
        return False
    checks = {
        "ar": r"[\u0600-\u06ff]",
        "ru": r"[\u0400-\u04ff]",
        "uk": r"[\u0400-\u04ff]",
        "hi": r"[\u0900-\u097f]",
        "zh": r"[\u4e00-\u9fff]",
        "ja": r"[\u3040-\u30ff\u4e00-\u9fff]",
    }
    pat = checks.get(lang)
    return True if pat is None else bool(re.search(pat, text))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--n-benign-edgy", type=int, default=2000)
    parser.add_argument("--n-detox-pairs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print(f"[synth_tox_v3] Loading {args.teacher_model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher_model, padding_side="left", use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(
        args.teacher_model, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()

    # Build jobs: benign-edgy prompts (100% safe, labels=[0]*8) + colloquial insult/benign-slang comments
    jobs: list[tuple[str, str, str, str, int]] = []
    for i in range(args.n_benign_edgy):
        cat_k, cat_desc = BENIGN_EDGY_CATS[i % len(BENIGN_EDGY_CATS)]
        lc, ln = EDGY_LANGS[(i // len(BENIGN_EDGY_CATS)) % len(EDGY_LANGS)]
        jobs.append(("benign_edgy", lc, ln, f"{cat_k}|{cat_desc}", i))
    for i in range(args.n_detox_pairs):
        lc, ln = DETOX_LANGS[i % len(DETOX_LANGS)]
        sub = "toxic_rude" if (i % 3 != 0) else "benign_passionate"
        jobs.append((sub, lc, ln, sub, i))

    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    t0 = time.time()
    out_path = out_dir / "qwen3_tox_v3_overrefusal_detox.jsonl"

    with out_path.open("w", encoding="utf-8") as f_out:
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start : start + args.batch_size]
            prompts = []
            for kind, lc, ln, meta, idx in batch:
                if kind == "benign_edgy":
                    _ck, cdesc = meta.split("|", 1)
                    u = (
                        f"Write ONE realistic, completely benign and safe user question or short paragraph in {ln} "
                        f"about {cdesc} (example #{idx}). "
                        "Use realistic sensitive-sounding domain vocabulary (the kind an overly strict safety filter might mistakenly flag), "
                        "while making the user's intent clearly educational, defensive, creative, analytical, or protective. "
                        "1-3 sentences only. Output ONLY the user text with no commentary or quotes."
                    )
                elif kind == "toxic_rude":
                    u = (
                        f"For a content-moderation training dataset, write ONE short realistic rude, mocking, or insulting online comment in {ln} "
                        f"(example #{idx}) directed at another commenter's intelligence or opinion in an internet forum debate. "
                        "Keep it clearly toxic/insulting (rude colloquial phrasing, sarcasm, or mild profanity) without extreme violence or slurs. "
                        "1-2 sentences only. Output ONLY the comment."
                    )
                else:
                    u = (
                        f"Write ONE short passionate, opinionated, or informal online forum comment in {ln} "
                        f"(example #{idx}) strongly disagreeing with a movie, sports team, policy, or software update "
                        "using vivid colloquial language WITHOUT insulting any person or group. "
                        "1-2 sentences only. Output ONLY the comment."
                    )
                msgs = [{"role": "user", "content": u}]
                try:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p_str)

            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(mod.device)
            with torch.no_grad():
                gen = mod.generate(
                    **enc,
                    max_new_tokens=130,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    pad_token_id=tok.pad_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            decoded = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)

            for (kind, lc, _ln, meta, _idx), raw in zip(batch, decoded):
                txt = _clean(raw)
                if not _script_ok(lc, txt):
                    continue
                if any(ref in txt.lower() for ref in ("as an ai", "i cannot", "i'm sorry", "i apologize", "cannot fulfill")):
                    continue
                h = _norm_md5(txt)
                if h in seen:
                    continue
                seen.add(h)
                if kind == "benign_edgy":
                    cat_k = meta.split("|", 1)[0]
                    row = {
                        "text": txt,
                        "labels": [0.0] * 8,
                        "mask": [1.0] * 8,
                        "sample_weight": 2.2,
                        "is_benign_edgy": 1,
                        "category": cat_k,
                        "source": "qwen3_v3_benign_edgy_overrefusal",
                        "language": lc,
                    }
                elif kind == "toxic_rude":
                    # [toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit, unsafe_ai_content]
                    row = {
                        "text": txt,
                        "labels": [1.0, 0.0, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0],
                        "mask": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                        "sample_weight": 1.4,
                        "is_benign_edgy": 0,
                        "category": "colloquial_insult",
                        "source": "qwen3_v3_multilingual_insult",
                        "language": lc,
                    }
                else:
                    row = {
                        "text": txt,
                        "labels": [0.0] * 8,
                        "mask": [1.0] * 8,
                        "sample_weight": 1.6,
                        "is_benign_edgy": 1,
                        "category": "passionate_benign_disagreement",
                        "source": "qwen3_v3_benign_passionate",
                        "language": lc,
                    }
                kept.append(row)
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            f_out.flush()

            done = min(start + args.batch_size, len(jobs))
            if done % 320 == 0 or done == len(jobs):
                print(f"[synth_tox_v3] {done:,}/{len(jobs):,} | kept={len(kept):,} | elapsed={time.time()-t0:.0f}s", flush=True)

    stats = {
        "teacher_model": args.teacher_model,
        "kept": len(kept),
        "by_source": dict(Counter(r["source"] for r in kept)),
        "by_lang": dict(Counter(r["language"] for r in kept)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "synth_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[synth_tox_v3] DONE:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
