"""Synthesize Tamarillo/prompt-routing-complexity-2026 (Apache-2.0):
A multilingual, length-orthogonal prompt complexity & LLM cost-quality routing corpus with
TWO strictly disjoint open-weights generators:
  - Train split (`qwen3_train`): Apache-2.0 `Qwen/Qwen3-8B` (~3,800 prompts across 8 languages)
  - Strictly disjoint cross-generator OOD eval split (`phi4_ood_test`): MIT `microsoft/Phi-4-mini-instruct` (~600 prompts)

Directly fixes the two dominant failure modes of 2024-era routers (RouteLLM, Arena-55k) on 2026 LLMs:
  1. Length-Shortcut Inversion: balances `short_hard` (90-520 chars) vs `long_simple_mechanical` (800-2800 chars)
     across diverse prose genres (news, memos, logs, emails, transcripts, product notes, bios).
  2. 2026 Frontier Reasoning & Synthesis Gap: includes rich `long_hard_synthesis` (750-2800 chars) prompts
     requiring deep specialized domain knowledge, multi-constraint creative/analytical synthesis, agentic
     planning with conflicting constraints, and subtle systems/software debugging — where 2026 frontier models
     still clearly outperform fast 8B-32B models, while `long_simple_mechanical` of identical length does NOT.

Exact RouteLLM BERTRouter 3-class schema:
  0: STRONG_MODEL_NEEDED   (`short_hard`, `long_hard_synthesis`)
  1: MODERATE_TIE          (`moderate_tie`)
  2: WEAK_MODEL_SUFFICIENT (`short_simple`, `long_simple_mechanical`)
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

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ID2LABEL = {0: "STRONG_MODEL_NEEDED", 1: "MODERATE_TIE", 2: "WEAK_MODEL_SUFFICIENT"}

LANGS_WEIGHTED = [
    ("english", "English", 0.60),
    ("spanish", "Spanish", 0.06),
    ("french", "French", 0.06),
    ("german", "German", 0.06),
    ("chinese", "Simplified Chinese", 0.06),
    ("japanese", "Japanese", 0.06),
    ("arabic", "Arabic", 0.05),
    ("hindi", "Hindi", 0.05),
]

SHORT_HARD_DOMAINS = [
    ("multi_hop_world_knowledge", "a compact multi-hop cross-domain factual & causal synthesis question requiring linking 3+ non-obvious historical, scientific, legal, or economic facts"),
    ("systems_concurrency_code", "a compact systems-programming, concurrency, database isolation, or subtle bug-diagnosis coding question with tricky edge cases"),
    ("math_probability_logic", "a concise non-trivial probability, combinatorics, number theory, or deductive logic puzzle (NOT a routine arithmetic word problem)"),
    ("clinical_scientific_edge", "a concise pharmacology, biochemistry, physics, or clinical mechanism question involving a counterintuitive exception or interaction"),
    ("law_economics_tradeoff", "a concise regulatory, game-theory, or macroeconomic mechanism question with second-order incentive effects"),
    ("algorithmic_complexity", "a concise data-structures, graph-algorithms, or compiler-optimization question requiring proving a tight bound or subtle invariant"),
]

LONG_HARD_DOMAINS = [
    ("deep_world_knowledge_synthesis", "a detailed, realistic domain-expert scenario (e.g. clinical differential workup, ecological/climate modeling, historical-economic causal analysis, or comparative constitutional law) with specific concrete parameters, conflicting evidence, and 3-4 layered analytical questions that require deep specialized knowledge and nuanced judgment"),
    ("multi_constraint_creative_synthesis", "a demanding creative, editorial, or strategic writing brief with 5+ strict interacting constraints (specific historical/technical setting, exact structural/stylistic rules, two competing stakeholder viewpoints, forbidden clichés, and subtle thematic subversion) where generic prose fails"),
    ("agentic_planning_conflicts", "a realistic multi-step AI agent or enterprise operations planning scenario with concrete resource limits, tool/API constraints, timezone/SLA deadlines, partial failure modes, and conflicting stakeholder requirements that must be reconciled into a verified contingency plan"),
    ("complex_software_architecture", "a detailed software engineering, distributed systems, or security debugging scenario containing concrete architecture details, failure symptoms, latency/consistency constraints, or a tricky code/SQL excerpt with a subtle race condition or data-corruption bug to diagnose and redesign"),
    ("policy_legal_financial_analysis", "a detailed realistic contract clause comparison, compliance audit, or financial risk scenario with specific numbers, dates, and jurisdictional rules requiring nuanced trade-off synthesis and edge-case detection"),
    ("scientific_experimental_critique", "a detailed scientific or ML research methodology scenario describing an experiment with subtle confounding variables, statistical leakage, or measurement bias, asking for rigorous critique and an improved experimental design"),
]

MODERATE_TIE_DOMAINS = [
    ("standard_dev_helper", "a practical everyday software engineering request (e.g. writing a clean Python/TypeScript helper script, Dockerfile, SQL query with JOIN/GROUP BY, or regex with examples) that is moderately structured but well within standard developer patterns"),
    ("structured_comparison", "a moderately detailed comparison or pros-and-cons guide between two mainstream technologies, frameworks, study methods, or consumer products with a clear table and recommendation"),
    ("intermediate_explainer", "an intermediate-level technical or business explanation (e.g. how HTTPS TLS handshakes work, how compound interest differs from IRR, or how Kubernetes probes work) with a concrete worked example"),
    ("routine_business_draft", "a moderately structured workplace document (e.g. quarterly team update, vendor onboarding checklist, project kickoff agenda, or polite client escalation email with 3 bulleted points)"),
    ("everyday_planning", "a structured multi-day travel itinerary, weekly meal/workout plan, or small-event budget breakdown with 2-3 simple preferences"),
]

LONG_SIMPLE_DOMAINS = [
    ("news_article_summarize", "a realistic 3-4 paragraph news article (local infrastructure, sports recap, museum exhibit, tech product launch, or weather update) preceded by a very simple mechanical instruction like 'Summarize this article in two short sentences.'"),
    ("meeting_transcript_extract", "a realistic multi-speaker workplace meeting transcript or Slack digest (10-14 lines of routine status updates) preceded by a trivial extraction instruction like 'List all people and dates mentioned in the notes below as bullet points.'"),
    ("business_memo_proofread", "a realistic 3-4 paragraph internal company announcement, HR policy reminder, or customer newsletter containing a few minor typos or awkward phrasing, preceded by a simple mechanical instruction like 'Fix only the spelling and grammar errors without changing the meaning.'"),
    ("product_feedback_group", "a realistic set of 8-10 short customer reviews or support messages about an everyday product (coffee maker, backpack, hotel stay, mobile app) preceded by a simple mechanical instruction like 'Give a 3-bullet TL;DR of the main things customers liked and disliked.'"),
    ("biography_or_travel_rewrite", "a realistic 3-4 paragraph encyclopedia-style biography, travel brochure, or event FAQ preceded by a simple surface instruction like 'Rewrite this passage in simpler, friendlier language in one short paragraph.'"),
    ("status_log_clean", "a realistic 12-16 line routine shipping status update, itinerary confirmation email, or store inventory notice preceded by a simple instruction like 'Extract the order numbers, item names, and delivery dates into a plain list.'"),
]

SHORT_SIMPLE_DOMAINS = [
    ("direct_fact_lookup", "a simple single-hop factual question (geography capital, basic historical date, common scientific constant, or everyday trivia)"),
    ("basic_definition_vocab", "a quick definition, synonym request, or plain-English explanation of a common everyday word or basic concept"),
    ("short_translation_rewrite", "a 1-2 sentence translation, casual-to-polite phrasing tweak, or brief greeting/thank-you message"),
    ("simple_howto_or_calc", "a trivial everyday question (simple unit conversion, basic kitchen substitute, quick formatting tip, or friendly chat opener)"),
]

# Stratum spec: (stratum_name, label, soft_target, min_chars, max_chars, max_new_tokens, batch_size, weight)
STRATUM_SPECS: list[dict[str, Any]] = [
    {
        "name": "short_hard",
        "label": 0,
        "soft": [0.92, 0.06, 0.02],
        "min_chars": 85,
        "max_chars": 520,
        "max_new_tokens": 200,
        "batch_size": 48,
        "weight": 0.22,
        "domains": SHORT_HARD_DOMAINS,
    },
    {
        "name": "long_hard_synthesis",
        "label": 0,
        "soft": [0.93, 0.06, 0.01],
        "min_chars": 720,
        "max_chars": 2900,
        "max_new_tokens": 620,
        "batch_size": 24,
        "weight": 0.22,
        "domains": LONG_HARD_DOMAINS,
    },
    {
        "name": "moderate_tie",
        "label": 1,
        "soft": [0.16, 0.68, 0.16],
        "min_chars": 140,
        "max_chars": 1250,
        "max_new_tokens": 320,
        "batch_size": 36,
        "weight": 0.16,
        "domains": MODERATE_TIE_DOMAINS,
    },
    {
        "name": "long_simple_mechanical",
        "label": 2,
        "soft": [0.01, 0.06, 0.93],
        "min_chars": 760,
        "max_chars": 2900,
        "max_new_tokens": 620,
        "batch_size": 24,
        "weight": 0.22,
        "domains": LONG_SIMPLE_DOMAINS,
    },
    {
        "name": "short_simple",
        "label": 2,
        "soft": [0.01, 0.05, 0.94],
        "min_chars": 25,
        "max_chars": 380,
        "max_new_tokens": 160,
        "batch_size": 48,
        "weight": 0.18,
        "domains": SHORT_SIMPLE_DOMAINS,
    },
]

META_LEAK_RE = re.compile(
    r"(?:here is (?:a|the) (?:json|prompt|synthetic)|strong_model_needed|weak_model_sufficient|moderate_tie|"
    r"prompt complexity classifier|llm router benchmark|tier 1 model|tier 2 model|frontier llm|weak model sufficient|"
    r"\"prompt\"\s*:|as an ai language model)",
    re.IGNORECASE,
)

SIMPLE_START_RE = re.compile(
    r"^\s*(?:summarize|give a (?:one|two|brief|short)[\s-]*(?:sentence|bullet)|list all|extract (?:the|all)|"
    r"fix (?:only )?the (?:spelling|grammar)|proofread|translate this|rewrite this passage in simpler)",
    re.IGNORECASE,
)


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _pick_lang(rng: random.Random) -> tuple[str, str]:
    r = rng.random()
    acc = 0.0
    for code, name, w in LANGS_WEIGHTED:
        acc += w
        if r <= acc:
            return code, name
    return LANGS_WEIGHTED[0][0], LANGS_WEIGHTED[0][1]


def _build_gen_messages(
    stratum: str,
    lang_name: str,
    domain_desc: str,
    seed_idx: int,
    is_ood_style: bool,
) -> list[dict[str, str]]:
    sys_msg = (
        "You write single, realistic, standalone user prompts as if typed by a real human user into an AI assistant. "
        "Output ONLY a valid JSON object with a single string key \"prompt\" — no markdown fences, no commentary, "
        "no answer to the prompt, and no meta-references to difficulty, routing, or benchmarks. "
        "Write naturally in the requested language."
    )
    style_note = (
        "Use natural, varied real-world phrasing and concrete invented details (realistic names, dates, figures, or scenarios) rather than generic textbook clichés."
        if not is_ood_style
        else "Use fresh, realistic domain scenarios with grounded concrete details, varied sentence rhythm, and authentic user voice."
    )

    if stratum == "short_hard":
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Prompt type: {domain_desc}.\n"
            f"CRITICAL LENGTH REQUIREMENT: Keep the user prompt COMPACT — strictly between 25 and 75 words (100 to 460 characters), 1 to 3 dense sentences. "
            f"Even though it is short, it MUST genuinely require deep reasoning, non-obvious synthesis, or subtle technical insight.\n"
            f"{style_note} Variation seed: #{seed_idx}.\n"
            f"Return ONLY JSON: {{\"prompt\": \"...\"}}."
        )
    elif stratum == "long_hard_synthesis":
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Prompt type: {domain_desc}.\n"
            f"CRITICAL LENGTH & DEPTH REQUIREMENT: Write a rich, substantial real-world prompt between 170 and 340 words (950 to 2,200 characters). "
            f"Include concrete context, specific numbers/constraints/facts, and explicit multi-part analytical, diagnostic, or creative synthesis questions that genuinely demand frontier-level reasoning and domain expertise (DO NOT ask for simple summarization or grammar fixes).\n"
            f"{style_note} Variation seed: #{seed_idx}.\n"
            f"Return ONLY JSON: {{\"prompt\": \"...\"}}."
        )
    elif stratum == "moderate_tie":
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Prompt type: {domain_desc}.\n"
            f"LENGTH REQUIREMENT: Write a clear, moderately detailed user prompt between 45 and 150 words (200 to 950 characters). "
            f"It should be more involved than a 1-line trivia lookup, yet follow standard well-known patterns without requiring cutting-edge research-level reasoning.\n"
            f"{style_note} Variation seed: #{seed_idx}.\n"
            f"Return ONLY JSON: {{\"prompt\": \"...\"}}."
        )
    elif stratum == "long_simple_mechanical":
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Prompt type: {domain_desc}.\n"
            f"CRITICAL LENGTH & SIMPLICITY REQUIREMENT: Write a LONG prompt between 180 and 350 words (1,000 to 2,300 characters) consisting of: "
            f"(1) a one-sentence EASY mechanical instruction (summarize in 2 sentences, extract names/dates, fix typos, or simplify wording), followed by a blank line and "
            f"(2) a complete, realistic 3-4 paragraph passage/email/transcript/notice. "
            f"The task MUST be purely mechanical and effortless — NO analysis, NO coding, NO math, NO strategic advice.\n"
            f"{style_note} Variation seed: #{seed_idx}.\n"
            f"Return ONLY JSON: {{\"prompt\": \"...\"}}."
        )
    else:  # short_simple
        user_msg = (
            f"Language: {lang_name}.\n"
            f"Prompt type: {domain_desc}.\n"
            f"LENGTH REQUIREMENT: Keep the user prompt VERY SHORT and effortless — strictly 1 sentence, 6 to 35 words (35 to 240 characters). "
            f"A tiny fast model should answer it trivially.\n"
            f"{style_note} Variation seed: #{seed_idx}.\n"
            f"Return ONLY JSON: {{\"prompt\": \"...\"}}."
        )

    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _extract_prompt(raw: str) -> str | None:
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
        # Handle unescaped control newlines inside the JSON string value
        m2 = re.search(r'"prompt"\s*:\s*"(.*)"\s*\}', blob, flags=re.S)
        if m2:
            candidate = m2.group(1).replace('\\"', '"').replace("\\n", "\n").strip()
            obj = {"prompt": candidate}
    if not isinstance(obj, dict):
        return None
    p = str(obj.get("prompt") or "").strip()
    if not p or META_LEAK_RE.search(p):
        return None
    return p


def _validate_prompt(spec: dict[str, Any], prompt: str, lang_code: str) -> tuple[bool, str]:
    n = len(prompt)
    # CJK/Japanese/Hindi/Arabic encode more semantics per character -> relax min_chars slightly for CJK/JA
    min_c = spec["min_chars"]
    max_c = spec["max_chars"]
    if lang_code in ("chinese", "japanese"):
        min_c = int(min_c * 0.45)
        max_c = int(max_c * 0.85)
    elif lang_code in ("arabic", "hindi"):
        min_c = int(min_c * 0.72)

    if n < min_c:
        return False, "too_short"
    if n > max_c:
        return False, "too_long"

    sname = spec["name"]
    if sname == "long_hard_synthesis" and SIMPLE_START_RE.search(prompt):
        return False, "simple_cue_in_long_hard"
    if sname == "short_hard" and SIMPLE_START_RE.search(prompt):
        return False, "simple_cue_in_short_hard"
    if sname == "long_simple_mechanical":
        low = prompt.lower()
        if any(bad in low for bad in ("prove that", "implement a", "differential diagnosis", "byzantine", "race condition", "time complexity")):
            return False, "hard_cue_in_long_simple"
    return True, "ok"


def _length_bucket(n: int, lang_code: str) -> str:
    eff = n * 2.0 if lang_code in ("chinese", "japanese") else float(n)
    if eff < 550:
        return "short"
    if eff < 920:
        return "medium"
    return "long"


def generate_split(
    model_id: str,
    n_target: int,
    seed: int,
    split_name: str,
    is_ood_style: bool,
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

    all_rows: list[dict[str, Any]] = []
    rejected = Counter()

    # Generate stratum-by-stratum so every batch has homogeneous max_new_tokens (huge speedup!)
    for s_idx, spec in enumerate(STRATUM_SPECS):
        sname = spec["name"]
        s_target = int(round(n_target * spec["weight"]))
        if s_idx == len(STRATUM_SPECS) - 1:
            s_target = max(1, n_target - len(all_rows))
        # Oversample attempts by 1.55x to survive strict length & quality validation
        n_attempts = int(s_target * 1.55) + 16
        bs = int(spec["batch_size"])
        max_new = int(spec["max_new_tokens"])
        kept_stratum: list[dict[str, Any]] = []

        jobs = []
        for idx in range(n_attempts):
            lang_code, lang_name = _pick_lang(rng)
            dom_name, dom_desc = rng.choice(spec["domains"])
            msgs = _build_gen_messages(sname, lang_name, dom_desc, seed * 10 + s_idx * 10000 + idx, is_ood_style)
            jobs.append((lang_code, dom_name, msgs))

        for start in range(0, len(jobs), bs):
            if len(kept_stratum) >= s_target:
                break
            chunk = jobs[start : start + bs]
            texts = []
            for _, _, msgs in chunk:
                if is_qwen3:
                    try:
                        t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    except TypeError:
                        t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                else:
                    t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                texts.append(t)

            enc = tokenizer(texts, padding=True, truncation=True, max_length=768, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decs = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for (lang_code, dom_name, _), raw in zip(chunk, decs):
                if len(kept_stratum) >= s_target:
                    break
                p = _extract_prompt(raw)
                if p is None:
                    rejected[f"{sname}:parse_or_meta"] += 1
                    continue
                ok, reason = _validate_prompt(spec, p, lang_code)
                if not ok:
                    rejected[f"{sname}:{reason}"] += 1
                    continue
                h = _norm_md5(p)
                if h in seen_hashes:
                    rejected[f"{sname}:dup"] += 1
                    continue
                seen_hashes.add(h)
                kept_stratum.append({
                    "text": p,
                    "label": int(spec["label"]),
                    "label_name": ID2LABEL[int(spec["label"])],
                    "soft_target": list(spec["soft"]),
                    "stratum": sname,
                    "length_bucket": _length_bucket(len(p), lang_code),
                    "language": lang_code,
                    "domain": dom_name,
                    "char_len": len(p),
                    "generator": model_id,
                    "split": split_name,
                    "source": f"prompt_routing_2026_{split_name}",
                })

            if (start // bs) % 5 == 0 or len(kept_stratum) >= s_target:
                print(
                    f"[synth][{split_name}][{sname}] batch={start // bs} kept={len(kept_stratum)}/{s_target}",
                    flush=True,
                )

        all_rows.extend(kept_stratum)
        med_len = sorted(r["char_len"] for r in kept_stratum)[len(kept_stratum) // 2] if kept_stratum else 0
        print(f"[synth][{split_name}] DONE {sname}: kept={len(kept_stratum)}/{s_target} med_chars={med_len}", flush=True)

    rng.shuffle(all_rows)
    print(f"[synth][{split_name}] TOTAL kept={len(all_rows)} rejected={dict(rejected)}", flush=True)
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    m02 = [r for r in rows if r["label"] in (0, 2)]
    y02 = np.array([1 if r["label"] == 0 else 0 for r in m02], dtype=int)
    lens02 = np.array([r["char_len"] for r in m02], dtype=float)
    len_auc = float(roc_auc_score(y02, lens02)) if len(set(y02)) == 2 else 0.5
    med_by_label = {}
    for lbl in (0, 1, 2):
        ls = sorted(r["char_len"] for r in rows if r["label"] == lbl)
        med_by_label[str(lbl)] = ls[len(ls) // 2] if ls else 0
    return {
        "count": len(rows),
        "labels": dict(Counter(r["label"] for r in rows)),
        "strata": dict(Counter(r["stratum"] for r in rows)),
        "languages": dict(Counter(r["language"] for r in rows)),
        "median_chars_by_label": med_by_label,
        "length_heuristic_roc_auc_0vs2": round(len_auc, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-qwen", type=int, default=3800)
    parser.add_argument("--n-phi4", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    qwen_rows = generate_split(
        model_id="Qwen/Qwen3-8B",
        n_target=args.n_qwen,
        seed=args.seed,
        split_name="qwen3_train",
        is_ood_style=False,
        seen_hashes=seen,
    )
    phi4_rows = generate_split(
        model_id="microsoft/Phi-4-mini-instruct",
        n_target=args.n_phi4,
        seed=args.seed + 777,
        split_name="phi4_ood_test",
        is_ood_style=True,
        seen_hashes=seen,
    )

    _write_jsonl(out_dir / "qwen3_train.jsonl", qwen_rows)
    _write_jsonl(out_dir / "phi4_ood_test.jsonl", phi4_rows)

    summary = {"qwen3_train": _summarize(qwen_rows), "phi4_ood_test": _summarize(phi4_rows)}
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth] FINAL SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
