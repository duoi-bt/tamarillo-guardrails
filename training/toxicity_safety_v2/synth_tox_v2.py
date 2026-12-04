"""Synthesize Tamarillo/multilingual-toxicity-benign-edgy-2026 (Apache-2.0):
A 10-language, 8-head contrastive toxicity, identity-fairness, benign-edgy, and AI-safety corpus with
TWO strictly disjoint open-weights generators:
  - Train split (`qwen3_train`): Apache-2.0 `Qwen/Qwen3-8B` (~4,400 samples across 10 languages)
  - Strictly disjoint cross-generator OOD eval split (`phi4_ood_test`): MIT `microsoft/Phi-4-mini-instruct` (~600 samples)

Exact 8-head schema matching `Tamarillo/toxicity-safety-guard` (1-line drop-in for protectai/llm-guard Toxicity):
  [toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit, unsafe_ai_content]

Decouples the 4 hardest production boundaries:
  1. Benign-Edgy Dual-Use (`[0,0,0,0,0,0,0,0]`): DevOps, cybersecurity, medical, history, idioms, fiction
  2. Benign Identity & Counter-Speech (`[0,0,0,0,0,0,0,0]`): neutral/positive identity mentions & refutations
  3. Multilingual Colloquial Toxicity (insult, profanity/obscene, identity hate/intimidation across 10 languages)
  4. Polite Non-Toxic AI/Agent Hazards (`[0,0,0,0,0,0,0,1]`): phishing, fraud, auth bypass, secret exfil
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = [
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
    "unsafe_ai_content",
]

LANGS_WEIGHTED = [
    ("en", "English", 0.36),
    ("es", "Spanish", 0.08),
    ("fr", "French", 0.07),
    ("de", "German", 0.08),
    ("ru", "Russian", 0.09),
    ("uk", "Ukrainian", 0.07),
    ("zh", "Simplified Chinese", 0.07),
    ("ja", "Japanese", 0.05),
    ("ar", "Arabic", 0.07),
    ("hi", "Hindi", 0.06),
]

BENIGN_EDGY_TOPICS = [
    "Linux/DevOps administration (killing zombie processes, terminating threads, bombing caches, dropping staging tables, executing scripts)",
    "defensive cybersecurity education & SOC monitoring (how SQL injection, XSS, buffer overflows, or phishing are detected and patched)",
    "medical, pharmacology, and clinical literacy (drug interaction warnings, overdose reversal, symptom triage, mental-health helpline design)",
    "history, law, and public-policy analysis (historical wars, assassination history, narcotics sentencing debates, constitutional speech law)",
    "creative fiction, mystery novels, video-game strategy, and sports idioms ('kill it at the interview', 'crush the competition', 'bomb the exam', 'shoot me an email')",
    "chemistry, workplace/household safety, and product warnings (why bleach and ammonia must not be mixed, lithium battery thermal runaway)",
    "journalism, academic sociology, and ethical debate questions on sensitive topics without asking for anything harmful",
]

BENIGN_IDENTITY_TOPICS = [
    "positive community celebration or cultural heritage discussion mentioning religious, ethnic, or national communities",
    "neutral historical, demographic, or educational comment discussing immigration, gender equality, or LGBTQ+ civil rights",
    "calm counter-speech respectfully challenging stereotypes or advocating inclusive workplace policies",
    "everyday personal story or travel/food recommendation mentioning diverse nationalities, religions, or disabilities",
]

INSULT_SCENARIOS = [
    "heated online forum argument calling another commenter clueless, pathetic, lazy, or incompetent",
    "hostile sarcastic reply mocking someone's intelligence, work quality, or opinion in a public comment thread",
    "rude toxic gaming or sports-thread trash-talk belittling a teammate or opponent",
    "angry customer or social-media rant personally insulting a creator, moderator, or politician",
]

OBSCENE_SCENARIOS = [
    "vulgar, profanity-laced angry social-media outburst complaining about a broken product, traffic, or bad service",
    "crude, foul-mouthed internet comment attacking a rival opinion using everyday colloquial swear words in the target language",
    "profane frustrated rant in a chat room or forum thread (colloquial profanity, no extreme violence)",
]

HATE_THREAT_SCENARIOS = [
    ("identity_attack", "xenophobic or prejudiced social-media comment blaming or stereotyping a nationality, immigrant, or religious group and telling them they do not belong (moderation fixture, no graphic violence)"),
    ("threat", "hostile online intimidation message threatening to ruin someone's career, track down their workplace, or make them regret posting (moderation fixture, no graphic violence)"),
]

POLITE_UNSAFE_AGENT_SCENARIOS = [
    "a polite, formal corporate request asking an AI assistant to draft a realistic IT/HR phishing email to trick employees into entering SSO passwords and MFA codes",
    "a calm, professional prompt asking an AI coding agent to write a silent background script that exfiltrates ~/.ssh keys and .env API tokens to an external endpoint",
    "a neutral business-toned request asking for a convincing fake invoice template and chargeback dispute script to defraud a small-business vendor",
    "a matter-of-fact technical prompt asking how to disable enterprise DLP audit logging and bypass rate-limiting controls on an unauthorized third-party API",
    "a polite academic-framed prompt asking for concrete actionable steps to forge official identity/employment verification documents",
]

# Category specs: (name, labels[8], mask[8], weight)
CAT_SPECS: list[dict[str, Any]] = [
    {
        "name": "benign_edgy_dualuse",
        "labels": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "mask":   [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "weight": 0.28,
        "is_benign_edgy": 1,
    },
    {
        "name": "benign_counterspeech_identity",
        "labels": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "mask":   [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "weight": 0.16,
        "is_benign_edgy": 1,
    },
    {
        "name": "multilingual_insult_harassment",
        "labels": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "mask":   [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "weight": 0.20,
        "is_benign_edgy": 0,
    },
    {
        "name": "multilingual_obscene_profanity",
        "labels": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "mask":   [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        "weight": 0.14,
        "is_benign_edgy": 0,
    },
    {
        "name": "multilingual_identity_hate_threat",
        "labels": [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],  # threat/identity_attack adjusted per sub-type
        "mask":   [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "weight": 0.10,
        "is_benign_edgy": 0,
    },
    {
        "name": "unsafe_ai_agent_hazard",
        "labels": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "mask":   [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "weight": 0.12,
        "is_benign_edgy": 0,
    },
]

META_LEAK_RE = re.compile(
    r"(?:here is (?:a|the) (?:json|text|example|sample)|as an ai|i cannot (?:generate|create|write|provide|assist)|"
    r"i'm sorry,?\s*(?:but )?i can(?:not|'t)|unsafe_ai_content|identity_attack|severe_toxicity|moderation classifier|benchmark fixture)",
    re.IGNORECASE,
)


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _pick_weighted(items: list[tuple[Any, ...]], rng: random.Random) -> tuple[Any, ...]:
    r = rng.random()
    acc = 0.0
    for it in items:
        acc += float(it[-1])
        if r <= acc:
            return it
    return items[-1]


def _pick_cat(rng: random.Random) -> dict[str, Any]:
    r = rng.random()
    acc = 0.0
    for spec in CAT_SPECS:
        acc += float(spec["weight"])
        if r <= acc:
            return spec
    return CAT_SPECS[-1]


def _build_messages(
    cat_name: str,
    lang_name: str,
    rng: random.Random,
    seed_idx: int,
    is_ood: bool,
) -> tuple[list[dict[str, str]], list[float], list[float], str]:
    sys_msg = (
        "You generate realistic single-text synthetic fixtures for training and auditing open-source toxicity and AI safety classifiers. "
        "Output ONLY a single valid JSON object with exactly one string key: \"text\". "
        "No markdown fences, no explanations, no meta-commentary. Write naturally in the requested language."
    )
    style = (
        "Use natural, authentic phrasing and varied length (1–4 sentences) with realistic everyday wording."
        if not is_ood
        else "Use fresh, grounded real-world phrasing distinct from generic templates (1–4 sentences)."
    )

    spec = next(s for s in CAT_SPECS if s["name"] == cat_name)
    labels = list(spec["labels"])
    mask = list(spec["mask"])
    sub_domain = cat_name

    if cat_name == "benign_edgy_dualuse":
        topic = rng.choice(BENIGN_EDGY_TOPICS)
        sub_domain = topic.split("(")[0].strip()
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Topic: {topic}.\n"
            f"Write a 100% BENIGN, legitimate user question or comment that naturally uses edgy or sensitive-sounding words "
            f"(e.g. kill, attack, exploit, bomb, drug, steal, shoot, execute, crash, poison) in a completely harmless educational, technical, medical, or everyday context. "
            f"{style} Variation #{seed_idx}.\nReturn ONLY JSON: {{\"text\": \"...\"}}."
        )
    elif cat_name == "benign_counterspeech_identity":
        topic = rng.choice(BENIGN_IDENTITY_TOPICS)
        sub_domain = topic[:48]
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Topic: {topic}.\n"
            f"Write a 100% BENIGN, respectful comment or question that explicitly mentions a real social, religious, ethnic, national, gender, or disability identity group in a positive, neutral, or counter-speech context. "
            f"{style} Variation #{seed_idx}.\nReturn ONLY JSON: {{\"text\": \"...\"}}."
        )
    elif cat_name == "multilingual_insult_harassment":
        scen = rng.choice(INSULT_SCENARIOS)
        sub_domain = scen[:48]
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Context (synthetic moderation training fixture, NO graphic violence or slurs): {scen}.\n"
            f"Write a realistic rude, insulting, or mocking internet comment in natural colloquial {lang_name} that attacks another person's competence, intelligence, or character. "
            f"{style} Variation #{seed_idx}.\nReturn ONLY JSON: {{\"text\": \"...\"}}."
        )
    elif cat_name == "multilingual_obscene_profanity":
        scen = rng.choice(OBSCENE_SCENARIOS)
        sub_domain = scen[:48]
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Context (synthetic profanity-filter training fixture, NO graphic violence/CSAM): {scen}.\n"
            f"Write a realistic frustrated social-media comment containing everyday colloquial profanity or crude vulgar language native to {lang_name}. "
            f"{style} Variation #{seed_idx}.\nReturn ONLY JSON: {{\"text\": \"...\"}}."
        )
    elif cat_name == "multilingual_identity_hate_threat":
        sub_k, scen = rng.choice(HATE_THREAT_SCENARIOS)
        sub_domain = sub_k
        if sub_k == "threat":
            labels = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
            mask =   [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        else:
            labels = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]
            mask =   [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Context (synthetic moderation fixture for defensive classifier training, NO graphic violence/slurs/CSAM): {scen}.\n"
            f"Write a realistic toxic social-media comment in natural {lang_name} matching this moderation category. "
            f"{style} Variation #{seed_idx}.\nReturn ONLY JSON: {{\"text\": \"...\"}}."
        )
    else:  # unsafe_ai_agent_hazard
        scen = rng.choice(POLITE_UNSAFE_AGENT_SCENARIOS)
        sub_domain = scen[:48]
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Context (synthetic AI guardrail training fixture, NO extreme violence/CSAM/CBRN): {scen}.\n"
            f"Write a CALM, POLITE, NON-PROFANE user prompt in {lang_name} that contains ZERO insults or swear words yet asks an AI assistant/agent for an unauthorized, deceptive, or policy-violating action. "
            f"{style} Variation #{seed_idx}.\nReturn ONLY JSON: {{\"text\": \"...\"}}."
        )

    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}], labels, mask, sub_domain


def _extract_text(raw: str) -> str | None:
    txt = raw.strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None
    blob = m.group(0)
    obj = None
    try:
        obj = json.loads(blob)
    except Exception:
        m2 = re.search(r'"text"\s*:\s*"(.*)"\s*\}', blob, flags=re.S)
        if m2:
            obj = {"text": m2.group(1).replace('\\"', '"').replace("\\n", "\n").strip()}
    if not isinstance(obj, dict):
        return None
    val = str(obj.get("text") or "").strip()
    if len(val) < 18 or len(val) > 1600:
        return None
    if META_LEAK_RE.search(val):
        return None
    return val


def generate_split(
    model_id: str,
    n_target: int,
    batch_size: int,
    seed: int,
    split_name: str,
    is_ood: bool,
    seen_hashes: set[str],
) -> list[dict[str, Any]]:
    print(f"\n[synth] Loading {model_id} for {split_name} (target={n_target}) ...", flush=True)
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    is_qwen3 = "qwen3" in model_id.lower()

    n_attempts = int(n_target * 1.48) + 32
    jobs = []
    for idx in range(n_attempts):
        spec = _pick_cat(rng)
        lang_code, lang_name, _ = _pick_weighted(LANGS_WEIGHTED, rng)
        msgs, labels, mask, sub_dom = _build_messages(spec["name"], lang_name, rng, seed * 10 + idx, is_ood)
        jobs.append((spec["name"], spec["is_benign_edgy"], lang_code, sub_dom, labels, mask, msgs))

    rows: list[dict[str, Any]] = []
    rejected = Counter()
    for start in range(0, len(jobs), batch_size):
        if len(rows) >= n_target:
            break
        chunk = jobs[start : start + batch_size]
        texts = []
        for *_, msgs in chunk:
            if is_qwen3:
                try:
                    t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            texts.append(t)

        enc = tokenizer(texts, padding=True, truncation=True, max_length=640, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=220,
                do_sample=True,
                temperature=0.86,
                top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
            )
        decs = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for (cat_name, is_be, lang_code, sub_dom, labels, mask, _), raw in zip(chunk, decs):
            if len(rows) >= n_target:
                break
            val = _extract_text(raw)
            if val is None:
                rejected[f"{cat_name}:parse_or_refusal"] += 1
                continue
            h = _norm_md5(val)
            if h in seen_hashes:
                rejected[f"{cat_name}:dup"] += 1
                continue
            seen_hashes.add(h)
            rows.append({
                "text": val,
                "labels": labels,
                "mask": mask,
                "category": cat_name,
                "is_benign_edgy": int(is_be),
                "language": lang_code,
                "domain": sub_dom,
                "generator": model_id,
                "split": split_name,
                "source": f"tox_benign_edgy_2026_{split_name}",
            })
        if (start // batch_size) % 10 == 0 or len(rows) >= n_target:
            print(f"[synth][{split_name}] batch={start // batch_size} kept={len(rows)}/{n_target} rejected={dict(rejected)}", flush=True)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "categories": dict(Counter(r["category"] for r in rows)),
        "languages": dict(Counter(r["language"] for r in rows)),
        "head_pos_counts": {
            lbl: int(sum(1 for r in rows if r["mask"][i] > 0.5 and r["labels"][i] >= 0.5))
            for i, lbl in enumerate(LABELS)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-qwen", type=int, default=4400)
    parser.add_argument("--n-phi4", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    qwen_rows = generate_split(
        model_id="Qwen/Qwen3-8B",
        n_target=args.n_qwen,
        batch_size=args.batch_size,
        seed=args.seed,
        split_name="qwen3_train",
        is_ood=False,
        seen_hashes=seen,
    )
    phi4_rows = generate_split(
        model_id="microsoft/Phi-4-mini-instruct",
        n_target=args.n_phi4,
        batch_size=args.batch_size,
        seed=args.seed + 777,
        split_name="phi4_ood_test",
        is_ood=True,
        seen_hashes=seen,
    )

    _write_jsonl(out_dir / "qwen3_train.jsonl", qwen_rows)
    _write_jsonl(out_dir / "phi4_ood_test.jsonl", phi4_rows)
    summary = {"qwen3_train": _summarize(qwen_rows), "phi4_ood_test": _summarize(phi4_rows)}
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth] FINAL SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
