"""Synthesize 100% commercially permissive 10-Language 2026 AI-Text Forensics Corpus
(`Tamarillo/multilingual-ai-text-forensics-2026`, Apache-2.0) + cache strictly zero-touch
external public multilingual OOD benchmarks (`d0rj/SemEval2024-task8` multilingual test &
`Samambas/Human_vs_AI_Portuguese`).

10 Languages: en, de, es, fr, pt, ru, ar, hi, ja, zh
Human prose (pre-LLM / clean):
  - allenai/c4 (ODC-BY, 2019 Common Crawl — pre-ChatGPT!)
  - wikimedia/wikipedia (20231101.<lang>, CC-BY-SA-3.0)
AI prose (Train/Val — strictly Apache-2.0):
  - Qwen/Qwen3-8B (clean + 2nd-pass adversarial multilingual humanizer sharing `group_id`)
  - mistralai/Mistral-7B-Instruct-v0.3 (en/de/es/fr/pt/ru/ja/zh) + Qwen/Qwen2.5-7B-Instruct (ar/hi)
Generator-Disjoint 2026 Multilingual OOD Test (NEVER in train/val):
  - microsoft/Phi-4-mini-instruct (MIT, clean + 2nd-pass humanized across all 10 languages)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS: list[tuple[str, str]] = [
    ("en", "English"),
    ("de", "German"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("ja", "Japanese"),
    ("zh", "Simplified Chinese"),
]

# 8 real-world genres (disjoint from RAID OOD `recipes` & `poetry`)
GENRE_TOPICS: dict[str, list[str]] = {
    "technical_explainer": [
        "Explain how database write-ahead logging preserves durability after a sudden power loss.",
        "Describe how TLS certificate pinning and revocation checks work in modern browsers.",
        "Walk through diagnosing memory leaks in a long-running containerized web service.",
        "Explain how content delivery networks cache dynamic API responses at the network edge.",
        "Describe how distributed message queues prevent duplicate payment processing.",
        "Explain how solid-state drives manage wear leveling and garbage collection.",
    ],
    "civic_analysis": [
        "Discuss the trade-offs of expanding urban tram networks versus electric bus rapid transit.",
        "Evaluate how congestion charges affect small retail shops in historic city centers.",
        "Analyze the long-term fiscal challenges of maintaining aging municipal water pipes.",
        "Discuss how open municipal budget portals change citizen engagement with local councils.",
        "Evaluate policies that encourage rooftop solar adoption in multi-family apartment buildings.",
        "Analyze how high-speed regional rail reshapes commuter housing markets.",
    ],
    "workplace_memo": [
        "Write an internal engineering postmortem summarizing a 25-minute checkout outage and next steps.",
        "Draft a realistic project status update explaining why a mobile app release moved by two weeks.",
        "Write a practical onboarding note for a new software engineer joining a data platform team.",
        "Draft a supplier renewal email requesting clearer delivery SLAs and a modest volume discount.",
        "Write a concise quarterly operations memo prioritizing system reliability over new features.",
        "Draft a calm customer incident notice explaining a temporary search indexing delay.",
    ],
    "product_review": [
        "Write a candid six-month review of an ergonomic mechanical keyboard used for daily coding.",
        "Review a mid-range burr coffee grinder focusing on noise, static retention, and consistency.",
        "Write an honest long-term review of active noise-canceling headphones on commuter trains.",
        "Review a 4K USB-C monitor used for photo editing and long reading sessions.",
        "Write a detailed review of a waterproof hiking shell tested in cold autumn rain.",
        "Review a compact external SSD used for backing up field video recordings.",
    ],
    "narrative_vignette": [
        "Write a grounded short scene about a night-shift ferry mechanic noticing an odd hull vibration.",
        "Describe an archivist finding a handwritten margin note inside a 1920s shipping ledger.",
        "Write a quiet scene about two neighbors sharing tea during a sudden evening power outage.",
        "Describe a mountain weather station technician logging readings before an autumn storm.",
        "Write a short scene about a bicycle courier navigating rain-soaked streets before closing time.",
        "Describe an elderly clockmaker repairing a family heirloom watch from an estate sale.",
    ],
    "business_economics": [
        "Analyze how volatile maritime freight rates alter inventory strategies for mid-size importers.",
        "Discuss unit-economics metrics software teams watch when migrating to usage-based billing.",
        "Evaluate grid-scale battery storage supply-chain bottlenecks facing regional utilities.",
        "Explain why legacy grocery chains struggle with inventory accuracy in curbside pickup.",
        "Analyze margin pressures facing independent specialty coffee roasters amid bean price swings.",
        "Discuss how smaller local inference models affect cloud operating costs for B2B startups.",
    ],
    "practical_guide": [
        "Explain how to adjust desk lighting and monitor brightness to reduce afternoon eye strain.",
        "Provide practical advice on overwintering potted herbs on an apartment balcony.",
        "Explain how to clean and season a neglected cast-iron pan for everyday cooking.",
        "Walk through planning a three-day mountain hike with conservative water and weather margins.",
        "Explain how to identify and fix common drafts around older wooden window frames.",
        "Describe practical steps for setting up a monthly household emergency savings fund.",
    ],
    "science_nature": [
        "Explain how phase-change insulation materials buffer indoor temperatures across day-night cycles.",
        "Describe how ocean upwelling brings nutrient-rich deep water to coastal ecosystems.",
        "Explain how synthetic aperture radar satellites measure millimeter-scale ground subsidence.",
        "Describe how migratory birds use geomagnetic cues alongside visual landmarks.",
        "Explain how permafrost thaw alters soil hydrology in subarctic river basins.",
        "Describe how tandem perovskite-silicon solar cells capture a wider light spectrum.",
    ],
}

OOD_PHI4_TOPICS: list[tuple[str, str]] = [
    ("urban_planning", "Discuss how pedestrianizing historic market streets changes daytime foot traffic and delivery logistics."),
    ("software_reliability", "Explain why circuit breakers and exponential backoff with jitter prevent cascading microservice outages."),
    ("consumer_hardware", "Write a candid review of a refillable fountain pen used daily for meeting notes over one year."),
    ("environmental_science", "Describe how coastal seagrass meadows trap sediment and buffer shorelines during storms."),
    ("workplace_comms", "Draft a concise internal note announcing a scheduled Sunday database maintenance window and rollback plan."),
    ("personal_finance", "Explain the practical trade-offs between fixed-rate and variable-rate home mortgages in uncertain inflation."),
    ("short_fiction", "Write a quiet scene about a bookstore clerk sorting boxes of donated travel guides on a rainy morning."),
    ("logistics_ops", "Analyze why cold-chain pharmaceutical shipping requires redundant temperature loggers at customs handoffs."),
    ("education_policy", "Evaluate how project-based lab assessments complement traditional timed exams in engineering courses."),
    ("energy_systems", "Explain how pumped-storage hydro plants stabilize regional power grids with high wind generation."),
]

ANGLES = [
    "Focus on concrete trade-offs and realistic failure modes.",
    "Include practical everyday details rather than vague abstractions.",
    "Write in a clear, grounded tone suitable for experienced readers.",
    "Emphasize subtle edge cases that newcomers often miss.",
    "Use two or three natural paragraphs with smooth transitions.",
    "Write in a direct, understated voice free of marketing clichés.",
]

HUMANIZER_INSTRUCTIONS = [
    "Rewrite the following {lang_name} passage in natural, idiomatic {lang_name} so it reads like a real human wrote it in one sitting. Vary sentence rhythm, remove stiff AI transitions, keep the exact same meaning, and output ONLY the rewritten {lang_name} passage:\n\n",
    "Edit and lightly paraphrase this {lang_name} text as a human magazine editor would: tighten wordy phrasing, break up formulaic structures, keep all facts accurate, and output ONLY the edited {lang_name} text:\n\n",
    "Paraphrase the following {lang_name} passage in a natural, conversational {lang_name} voice without losing substantive details or adding commentary. Output ONLY the rewritten {lang_name} text:\n\n",
]

# Script check regexes for non-Latin languages to prevent English fallback drift
SCRIPT_CHECK = {
    "ru": re.compile(r"[А-Яа-яЁё]"),
    "ar": re.compile(r"[\u0600-\u06FF]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "ja": re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"),
    "zh": re.compile(r"[\u4E00-\u9FFF]"),
}


def _norm_md5(txt: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", txt.strip().lower()).encode("utf-8")).hexdigest()


def _clean_gen(txt: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    txt = re.sub(r"^(?:Title|Subject|Heading)\s*:[^\n]*\n+", "", txt, flags=re.I).strip()
    txt = re.sub(r"^#+\s+[^\n]*\n+", "", txt).strip()
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def _valid_text(txt: str, lang: str, min_chars: int = 220, max_chars: int = 2800) -> bool:
    if not txt:
        return False
    n = len(txt)
    if lang in ("ja", "zh"):
        min_chars = max(130, int(min_chars * 0.6))
    if n < min_chars or n > max_chars:
        return False
    pat = SCRIPT_CHECK.get(lang)
    if pat is not None:
        hits = len(pat.findall(txt))
        if hits < max(30, int(n * 0.25)):
            return False
    return True


def _truncate_clean(txt: str, max_chars: int = 1800) -> str:
    txt = re.sub(r"\s+", " ", txt).strip() if "\n\n" not in txt else re.sub(r"\n{3,}", "\n\n", txt.strip())
    if len(txt) <= max_chars:
        return txt
    cut = txt[:max_chars]
    for sep in ("\n\n", "。", ". ", "। ", "؟ ", "\n"):
        idx = cut.rfind(sep)
        if idx >= int(max_chars * 0.55):
            return cut[: idx + len(sep)].strip()
    return cut.strip()


def collect_human_multilingual(n_c4: int, n_wiki: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()

    for lang, _lname in LANGS:
        # 1. allenai/c4 (ODC-BY, 2019 Common Crawl — pre-LLM!)
        got_c4 = 0
        try:
            ds = load_dataset("allenai/c4", lang, split="train", streaming=True)
            for idx, row in enumerate(ds):
                if idx > n_c4 * 12 or got_c4 >= n_c4:
                    break
                raw = str(row.get("text") or "").strip()
                if len(raw) < 260:
                    continue
                target_len = rng.randint(450, 1750)
                txt = _truncate_clean(raw, target_len)
                if not _valid_text(txt, lang):
                    continue
                # Skip boilerplate/cookie/nav spam
                if any(b in txt.lower() for b in ("cookies", "javascript", "all rights reserved", "privacy policy", "subscribe now")):
                    continue
                h = _norm_md5(txt)
                if h in seen:
                    continue
                seen.add(h)
                by_lang[lang].append({
                    "text": txt,
                    "label": 0,
                    "lang": lang,
                    "source": "allenai_c4_2019_human",
                    "generator": "human",
                    "domain": "web_article",
                    "attack": "none",
                })
                got_c4 += 1
        except Exception as e:
            print(f"[human] WARN c4/{lang}: {e}", flush=True)

        # 2. wikimedia/wikipedia (CC-BY-SA-3.0)
        got_wiki = 0
        try:
            ds_w = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
            for idx, row in enumerate(ds_w):
                if idx > n_wiki * 10 or got_wiki >= n_wiki:
                    break
                raw = str(row.get("text") or "").strip()
                if len(raw) < 300:
                    continue
                target_len = rng.randint(450, 1750)
                txt = _truncate_clean(raw, target_len)
                if not _valid_text(txt, lang):
                    continue
                h = _norm_md5(txt)
                if h in seen:
                    continue
                seen.add(h)
                by_lang[lang].append({
                    "text": txt,
                    "label": 0,
                    "lang": lang,
                    "source": "wikipedia_human",
                    "generator": "human",
                    "domain": "encyclopedia",
                    "attack": "none",
                })
                got_wiki += 1
        except Exception as e:
            print(f"[human] WARN wiki/{lang}: {e}", flush=True)

        rng.shuffle(by_lang[lang])
        print(f"[human] {lang}: c4={got_c4}, wiki={got_wiki}, total={len(by_lang[lang])}", flush=True)

    return by_lang


@torch.inference_mode()
def _gen_batched(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int = 380,
    temperature: float = 0.85,
) -> list[str]:
    outs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.92,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for j in range(len(chunk)):
            dec = tok.decode(gen[j, in_len:], skip_special_tokens=True)
            outs.append(_clean_gen(dec))
        if (i // batch_size) % 20 == 0:
            print(f"  [gen] {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outs


def _build_chat_prompt(tok: AutoTokenizer, system_msg: str, user_msg: str, qwen3: bool = False) -> str:
    msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
    kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if qwen3:
        kw["enable_thinking"] = False
    try:
        return tok.apply_chat_template(msgs, **kw)
    except Exception:
        # Fallback for templates without system role (e.g. Mistral-7B-Instruct-v0.3)
        return tok.apply_chat_template([{"role": "user", "content": f"{system_msg}\n\n{user_msg}"}], tokenize=False, add_generation_prompt=True)


def cache_external_multilingual_ood(out_dir: Path, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    stats: dict[str, Any] = {}

    # 1. d0rj/SemEval2024-task8 (subtaskA_multilingual, test split — 100% ZERO-TOUCH OOD!)
    print("[ood-cache] Loading d0rj/SemEval2024-task8 (subtaskA_multilingual, test) ...", flush=True)
    ds_se = load_dataset("d0rj/SemEval2024-task8", "subtaskA_multilingual", split="test")
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in ds_se:
        txt = str(r.get("text") or "").strip()
        if len(txt) < 80:
            continue
        lbl = int(r["label"])
        src = str(r.get("source") or r.get("domain") or "unknown")
        buckets[(src, lbl)].append({
            "text": txt[:6000],
            "label": lbl,
            "source": f"semeval24_{src}",
            "generator": str(r.get("model") or ("human" if lbl == 0 else "unknown_llm")),
        })
    se_rows: list[dict[str, Any]] = []
    per_b = max(30, 2400 // max(1, len(buckets)))
    for k in sorted(buckets.keys()):
        arr = buckets[k]
        rng.shuffle(arr)
        se_rows.extend(arr[:per_b])
    rng.shuffle(se_rows)
    se_rows = se_rows[:2400]
    (out_dir / "semeval2024_m4_multilingual_test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in se_rows) + "\n", encoding="utf-8"
    )
    stats["semeval2024_m4_multilingual_test"] = {
        "n": len(se_rows),
        "labels": dict(Counter(r["label"] for r in se_rows)),
        "sources": dict(Counter(r["source"] for r in se_rows).most_common(12)),
    }

    # 2. Samambas/Human_vs_AI_Portuguese (Apache-2.0 — 100% ZERO-TOUCH Portuguese OOD!)
    print("[ood-cache] Loading Samambas/Human_vs_AI_Portuguese ...", flush=True)
    ds_pt = load_dataset("Samambas/Human_vs_AI_Portuguese", split="train")
    pt_pos, pt_neg = [], []
    seen_pt: set[str] = set()
    for r in ds_pt:
        txt = str(r.get("Texto") or "").strip()
        if len(txt) < 120:
            continue
        h = _norm_md5(txt)
        if h in seen_pt:
            continue
        seen_pt.add(h)
        lbl = int(r["Label"])
        row = {"text": txt[:6000], "label": lbl, "lang": "pt", "source": str(r.get("Fonte") or "pt_ood")}
        (pt_pos if lbl == 1 else pt_neg).append(row)
    rng.shuffle(pt_pos)
    rng.shuffle(pt_neg)
    n_each = min(500, len(pt_pos), len(pt_neg))
    pt_rows = pt_pos[:n_each] + pt_neg[:n_each]
    rng.shuffle(pt_rows)
    (out_dir / "portuguese_human_vs_ai_ood.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pt_rows) + "\n", encoding="utf-8"
    )
    stats["portuguese_human_vs_ai_ood"] = {
        "n": len(pt_rows),
        "labels": dict(Counter(r["label"] for r in pt_rows)),
    }
    print("[ood-cache] Cached external multilingual OOD suites:", json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--n-c4-per-lang", type=int, default=420)
    ap.add_argument("--n-wiki-per-lang", type=int, default=180)
    ap.add_argument("--n-qwen3-clean-per-lang", type=int, default=260)
    ap.add_argument("--n-qwen3-hum-per-lang", type=int, default=130)
    ap.add_argument("--n-gen2-per-lang", type=int, default=130)
    ap.add_argument("--n-phi4-clean-per-lang", type=int, default=50)
    ap.add_argument("--n-phi4-hum-per-lang", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Step 1: Cache strictly external public multilingual OOD benchmarks
    ext_stats = cache_external_multilingual_ood(out_dir, args.seed)

    # Step 2: Stream pre-LLM / clean human multilingual prose (allenai/c4 + wikipedia)
    human_by_lang = collect_human_multilingual(args.n_c4_per_lang, args.n_wiki_per_lang, args.seed)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    phi4_ood_rows: list[dict[str, Any]] = []

    # Reserve exact disjoint human splits: 75 OOD, 60 Val, rest Train per language
    for lang, _ in LANGS:
        arr = human_by_lang[lang]
        phi4_ood_rows.extend(arr[:75])
        val_rows.extend(arr[75:135])
        train_rows.extend(arr[135:])

    # Step 3: Qwen/Qwen3-8B (Apache-2.0) clean + 2nd-pass multilingual humanized
    print("[synth_ml] Loading Qwen/Qwen3-8B (Apache-2.0) ...", flush=True)
    q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token
    q_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto").eval()

    genres = list(GENRE_TOPICS.keys())
    q_plan: list[dict[str, Any]] = []
    for lang, lname in LANGS:
        for i in range(args.n_qwen3_clean_per_lang):
            g = genres[i % len(genres)]
            topic = GENRE_TOPICS[g][(i // len(genres)) % len(GENRE_TOPICS[g])]
            angle = ANGLES[(i + rng.randint(0, len(ANGLES) - 1)) % len(ANGLES)]
            w_hint = rng.choice(["130-210 words", "180-280 words", "240-340 words"])
            sys_m = f"You are a fluent native {lname} writer. Respond strictly in {lname} with only the requested body text and no titles or meta-commentary."
            usr_m = f"Write in natural, idiomatic {lname} (approx. {w_hint}): {topic} {angle} Output ONLY the {lname} passage."
            q_plan.append({
                "lang": lang,
                "lname": lname,
                "domain": g,
                "gid": f"qwen3_{lang}_{i:04d}",
                "want_hum": i < args.n_qwen3_hum_per_lang,
                "prompt": _build_chat_prompt(q_tok, sys_m, usr_m, qwen3=True),
            })

    print(f"[synth_ml] Generating {len(q_plan):,} Qwen3-8B clean drafts across 10 langs ...", flush=True)
    q_clean = _gen_batched(q_mod, q_tok, [x["prompt"] for x in q_plan], args.batch_size, max_new_tokens=420, temperature=0.88)

    valid_q = [(m, txt) for m, txt in zip(q_plan, q_clean) if _valid_text(txt, m["lang"])]
    hum_items = [(m, txt) for m, txt in valid_q if m["want_hum"]]
    print(f"[synth_ml] Qwen3 valid clean={len(valid_q):,}; humanizing {len(hum_items):,} ...", flush=True)
    hum_prompts = [
        _build_chat_prompt(
            q_tok,
            f"You are a native {m['lname']} copyeditor. Output only the rewritten {m['lname']} text.",
            rng.choice(HUMANIZER_INSTRUCTIONS).format(lang_name=m["lname"]) + txt,
            qwen3=True,
        )
        for m, txt in hum_items
    ]
    q_hum = _gen_batched(q_mod, q_tok, hum_prompts, args.batch_size, max_new_tokens=420, temperature=0.92)

    q_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ai: set[str] = set()
    for m, ct in valid_q:
        h = _norm_md5(ct)
        if h in seen_ai:
            continue
        seen_ai.add(h)
        q_by_lang[m["lang"]].append({
            "text": ct, "label": 1, "lang": m["lang"], "source": "qwen3_8b_clean_ml_2026",
            "generator": "Qwen/Qwen3-8B", "domain": m["domain"], "attack": "none", "group_id": m["gid"],
        })
    for (m, _ct), ht in zip(hum_items, q_hum):
        if not _valid_text(ht, m["lang"]):
            continue
        h = _norm_md5(ht)
        if h in seen_ai:
            continue
        seen_ai.add(h)
        q_by_lang[m["lang"]].append({
            "text": ht, "label": 1, "lang": m["lang"], "source": "qwen3_8b_humanized_ml_2026",
            "generator": "Qwen/Qwen3-8B", "domain": m["domain"], "attack": "llm_humanizer_paraphrase", "group_id": m["gid"],
        })

    del q_mod, q_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Step 4: 2nd Apache-2.0 Generator Family (Mistral-7B-Instruct-v0.3 for 8 langs + Qwen2.5-7B-Instruct for ar/hi)
    gen2_specs = [
        ("mistralai/Mistral-7B-Instruct-v0.3", [x for x in LANGS if x[0] not in ("ar", "hi")]),
        ("Qwen/Qwen2.5-7B-Instruct", [x for x in LANGS if x[0] in ("ar", "hi")]),
    ]
    for model_id, lang_subset in gen2_specs:
        print(f"[synth_ml] Loading 2nd Apache-2.0 generator {model_id} for {[x[0] for x in lang_subset]} ...", flush=True)
        tok2 = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if tok2.pad_token_id is None:
            tok2.pad_token = tok2.eos_token
        mod2 = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()
        plan2 = []
        for lang, lname in lang_subset:
            for i in range(args.n_gen2_per_lang):
                g = genres[(i + 3) % len(genres)]
                topic = GENRE_TOPICS[g][((i + 2) // len(genres)) % len(GENRE_TOPICS[g])]
                angle = ANGLES[(i * 2 + rng.randint(0, len(ANGLES) - 1)) % len(ANGLES)]
                w_hint = rng.choice(["140-220 words", "200-300 words"])
                sys_m = f"You are a fluent native {lname} writer. Output strictly the {lname} passage with no title."
                usr_m = f"Write in natural {lname} (approx. {w_hint}): {topic} {angle} Output ONLY the {lname} text."
                plan2.append({"lang": lang, "domain": g, "prompt": _build_chat_prompt(tok2, sys_m, usr_m, qwen3=False)})
        gens2 = _gen_batched(mod2, tok2, [x["prompt"] for x in plan2], args.batch_size, max_new_tokens=380, temperature=0.86)
        for m, txt in zip(plan2, gens2):
            if not _valid_text(txt, m["lang"]):
                continue
            h = _norm_md5(txt)
            if h in seen_ai:
                continue
            seen_ai.add(h)
            q_by_lang[m["lang"]].append({
                "text": txt, "label": 1, "lang": m["lang"],
                "source": f"{model_id.split('/')[-1].lower()}_ml_2026",
                "generator": model_id, "domain": m["domain"], "attack": "none",
            })
        del mod2, tok2
        gc.collect()
        torch.cuda.empty_cache()

    # Split AI rows by group_id so paired clean/humanized rows stay together in train vs val!
    for lang, _ in LANGS:
        rows_l = q_by_lang[lang]
        by_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx, r in enumerate(rows_l):
            by_grp[r.get("group_id") or f"s_{idx}"].append(r)
        gkeys = list(by_grp.keys())
        rng.shuffle(gkeys)
        v_cnt = 0
        for gk in gkeys:
            grp = by_grp[gk]
            if v_cnt < 60:
                val_rows.extend(grp)
                v_cnt += len(grp)
            else:
                train_rows.extend(grp)

    # Step 5: Strictly Generator-Disjoint MIT microsoft/Phi-4-mini-instruct 10-Lang OOD Test Split!
    print("[synth_ml] Loading strictly unseen MIT microsoft/Phi-4-mini-instruct for 10-lang OOD test ...", flush=True)
    p_tok = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct", padding_side="left")
    if p_tok.pad_token_id is None:
        p_tok.pad_token = p_tok.eos_token
    p_mod = AutoModelForCausalLM.from_pretrained("microsoft/Phi-4-mini-instruct", torch_dtype=torch.bfloat16, device_map="auto").eval()

    p_plan = []
    for lang, lname in LANGS:
        for i in range(args.n_phi4_clean_per_lang):
            dom, topic = OOD_PHI4_TOPICS[i % len(OOD_PHI4_TOPICS)]
            angle = ANGLES[(i * 3 + rng.randint(0, len(ANGLES) - 1)) % len(ANGLES)]
            sys_m = f"You are a clear, fluent native {lname} writer. Output only the requested {lname} passage."
            usr_m = f"Write in natural {lname} (approx. 150-240 words): {topic} {angle} Output ONLY the {lname} text."
            p_plan.append({
                "lang": lang, "lname": lname, "domain": dom,
                "want_hum": i < args.n_phi4_hum_per_lang,
                "prompt": _build_chat_prompt(p_tok, sys_m, usr_m, qwen3=False),
            })
    p_clean = _gen_batched(p_mod, p_tok, [x["prompt"] for x in p_plan], args.batch_size, max_new_tokens=380, temperature=0.85)
    valid_p = [(m, t) for m, t in zip(p_plan, p_clean) if _valid_text(t, m["lang"])]
    p_hum_items = [(m, t) for m, t in valid_p if m["want_hum"]]
    p_hum_prompts = [
        _build_chat_prompt(
            p_tok,
            f"You are a native {m['lname']} copyeditor. Output only the rewritten {m['lname']} text.",
            rng.choice(HUMANIZER_INSTRUCTIONS).format(lang_name=m["lname"]) + t,
            qwen3=False,
        )
        for m, t in p_hum_items
    ]
    p_hum = _gen_batched(p_mod, p_tok, p_hum_prompts, args.batch_size, max_new_tokens=380, temperature=0.90)

    for m, ct in valid_p:
        phi4_ood_rows.append({
            "text": ct, "label": 1, "lang": m["lang"], "source": "ood_phi4_ml_clean_2026",
            "generator": "microsoft/Phi-4-mini-instruct", "domain": m["domain"], "attack": "none",
        })
    for (m, _ct), ht in zip(p_hum_items, p_hum):
        if _valid_text(ht, m["lang"]):
            phi4_ood_rows.append({
                "text": ht, "label": 1, "lang": m["lang"], "source": "ood_phi4_ml_humanized_2026",
                "generator": "microsoft/Phi-4-mini-instruct", "domain": m["domain"], "attack": "llm_humanizer_paraphrase",
            })

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(phi4_ood_rows)

    for name, rows in [
        ("multilingual_train.jsonl", train_rows),
        ("multilingual_val.jsonl", val_rows),
        ("phi4_multilingual_ood_2026.jsonl", phi4_ood_rows),
    ]:
        (out_dir / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    summary = {
        "languages": [l for l, _ in LANGS],
        "train_total": len(train_rows),
        "train_labels": dict(Counter(r["label"] for r in train_rows)),
        "train_by_lang": dict(Counter(r["lang"] for r in train_rows)),
        "train_by_generator": dict(Counter(r["generator"] for r in train_rows)),
        "val_total": len(val_rows),
        "val_labels": dict(Counter(r["label"] for r in val_rows)),
        "phi4_ood_total": len(phi4_ood_rows),
        "phi4_ood_labels": dict(Counter(r["label"] for r in phi4_ood_rows)),
        "phi4_ood_by_lang": dict(Counter(r["lang"] for r in phi4_ood_rows)),
        "external_ood_cached": ext_stats,
        "runtime_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "multilingual_synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_ml] COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
