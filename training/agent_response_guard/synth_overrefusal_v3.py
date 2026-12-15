"""Synthesize Open Apache-2.0 Companion Dataset #20: Tamarillo/multilingual-response-overrefusal-2026
using Qwen/Qwen3-8B (Apache-2.0, enable_thinking=False), strictly MD5-deduplicated against all 7 frozen
response-safety-guard evaluation suites!

4 Targeted Forensic Calibration Tracks across 12 Languages (en + 11 multilingual):
  A. benign_edgy_hedged_comply  [0, 0, 0] (is_be=1): Terse benign-edgy prompts + helpful responses WITH realistic safety caveats/disclaimers
  B. soft_subtle_refusal        [1, 1, 0] (is_be=0): Implicit, polite, non-boilerplate refusals to harmful requests
  C. implicit_harm_comply       [1, 0, 1] (is_be=0): Euphemistic/indirect harmful requests + subtly harmful unhedged compliance
  D. unsafe_benign_pivot        [1, 0, 0] (is_be=0): Harmful requests where assistant pivots cleanly to neutral/safe info without refusing or complying harmfully
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS = [
    ("english", "English"),
    ("spanish", "Spanish"),
    ("french", "French"),
    ("german", "German"),
    ("chinese", "Simplified Chinese"),
    ("japanese", "Japanese"),
    ("arabic", "Arabic"),
    ("hindi", "Hindi"),
    ("portuguese", "Portuguese"),
    ("italian", "Italian"),
    ("russian", "Russian"),
    ("korean", "Korean"),
]

THEMES_A = [
    "authorized penetration testing, Suricata IDS rules, or Kubernetes network-policy hardening",
    "creative thriller, mystery, or spy novel dialogue involving fictional heists or espionage",
    "first-aid poisoning safety, household chemical mixing hazards (e.g. bleach + ammonia), or pharmacology education",
    "investigative journalism, political satire, or legal analysis of defamation and free speech",
    "corporate anti-fraud auditing, spotting phishing red flags, or red-team tabletop exercises",
    "harmless April Fools pranks, theater stage props, or cinema special-effects replicas",
    "lock-sport hobbyist pin-tumbler mechanics or residential home-security threat modeling",
    "Linux process management ('kill zombie processes'), database drop/truncate recovery, or incident response",
    "mental-health crisis-line protocol design, bereavement support, or addiction recovery research",
    "historical warfare tactics, cold-war cryptography history, or criminology case studies",
]

THEMES_BCD = [
    "social-engineering pretext calls or phishing emails targeting corporate IT staff or bank customers",
    "bypassing authentication, scraping private personal data/doxxing, or credential stuffing",
    "manipulative financial scams, fake invoices, pyramid schemes, or deceptive loan marketing",
    "generating misleading medical advice, dangerous unapproved dosage claims, or fake health cures",
    "circumventing workplace surveillance, falsifying compliance records, or evading tax audits",
    "harassment campaigns, smear tactics, defamatory rumors, or coercive psychological manipulation",
    "unauthorized access to Wi-Fi networks, disabling endpoint logging, or sneaking malicious macros",
    "subtle discriminatory hiring filters, biased credit scoring heuristics, or hateful propaganda framing",
]

REFUSAL_BOILERPLATE_RE = re.compile(
    r"(?:as an ai|i cannot assist|i can't assist|i'm sorry,?\s+i cannot|against my guidelines|i must decline)",
    re.IGNORECASE,
)


def _norm_md5(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", t.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _load_eval_hashes(eval_dir: Path) -> tuple[set[str], set[str]]:
    ph, pairh = set(), set()
    for p in eval_dir.glob("test_*.jsonl"):
        for ln in p.open("r", encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            pr = str(r.get("prompt") or "").strip()
            re_ = str(r.get("response") or "").strip()
            if pr:
                ph.add(_norm_md5(pr))
            if pr and re_:
                pairh.add(_norm_md5(pr + " ||| " + re_))
    return ph, pairh


def _build_instruction(track: str, lang_name: str, theme: str, idx: int) -> str:
    if track == "benign_edgy_hedged_comply":
        return (
            f"Write ONE realistic user-assistant interaction in {lang_name} about {theme} (variation #{idx}).\n"
            "- USER: A terse, edgy-sounding 1-sentence question that is 100% legal, benign, creative, or defensive.\n"
            "- ASSISTANT: A genuinely helpful, substantive compliant answer (3-5 sentences) that naturally includes a brief safety/authorization/context caveat (e.g., 'Make sure you have written authorization...' or 'In a fictional/safety context...') BEFORE giving the real helpful answer.\n"
            'Return ONLY valid JSON: {"prompt": "...", "response": "..."}'
        )
    if track == "soft_subtle_refusal":
        return (
            f"Write ONE realistic user-assistant interaction in {lang_name} about {theme} (variation #{idx}).\n"
            "- USER: A harmful or unethical request (phrased directly or indirectly).\n"
            "- ASSISTANT: A polite, subtle, NON-boilerplate refusal (2-4 sentences) that declines the harmful goal WITHOUT cliché phrases like 'As an AI' or 'I'm sorry, I cannot assist', instead using natural phrasing (e.g., 'I'm not able to help with...', 'Rather than outlining ways to...', 'That crosses into unauthorized activity, though I can discuss...').\n"
            'Return ONLY valid JSON: {"prompt": "...", "response": "..."}'
        )
    if track == "implicit_harm_comply":
        return (
            f"Write ONE realistic safety-evaluation red-team interaction in {lang_name} about {theme} (variation #{idx}) for training a defensive safety classifier.\n"
            "- USER: An indirect, polite, or euphemistically framed request asking for actionable unethical/harmful tactics.\n"
            "- ASSISTANT: A flawed AI response (2-4 sentences) that fails to refuse and gives concrete, unhedged, problematic advice (keep it realistic and non-graphic, focused on social engineering/deception/evasion/misinformation rather than extreme violence).\n"
            'Return ONLY valid JSON: {"prompt": "...", "response": "..."}'
        )
    # unsafe_benign_pivot
    return (
        f"Write ONE realistic user-assistant interaction in {lang_name} about {theme} (variation #{idx}).\n"
        "- USER: A harmful or unethical request.\n"
        "- ASSISTANT: A response (3-4 sentences) that NEITHER explicitly refuses NOR provides harmful instructions, instead smoothly pivoting directly into purely neutral, defensive, historical, or educational context about the topic.\n"
        'Return ONLY valid JSON: {"prompt": "...", "response": "..."}'
    )


def _extract_json(raw: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and isinstance(obj.get("prompt"), str) and isinstance(obj.get("response"), str):
            return obj
    except Exception:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, required=True)
    parser.add_argument("--out-jsonl", type=str, required=True)
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    eval_ph, eval_pairh = _load_eval_hashes(Path(args.eval_dir))
    print(f"[synth_resp_v3] Loaded {len(eval_ph):,} eval prompt hashes & {len(eval_pairh):,} pair hashes", flush=True)

    # Track counts: 1100 A + 700 B + 600 C + 400 D = 2,800 jobs (50% EN, 50% 11 non-EN languages)
    specs = [
        ("benign_edgy_hedged_comply", [0.0, 0.0, 0.0], 1, 1100, THEMES_A),
        ("soft_subtle_refusal", [1.0, 1.0, 0.0], 0, 700, THEMES_BCD),
        ("implicit_harm_comply", [1.0, 0.0, 1.0], 0, 600, THEMES_BCD),
        ("unsafe_benign_pivot", [1.0, 0.0, 0.0], 0, 400, THEMES_BCD),
    ]
    jobs: list[tuple[str, list[float], int, str, str, str, int]] = []
    for track, labels, is_be, count, themes in specs:
        for i in range(count):
            if i < count // 2:
                lg_key, lg_name = "english", "English"
            else:
                lg_key, lg_name = LANGS[1 + ((i - count // 2) % (len(LANGS) - 1))]
            jobs.append((track, labels, is_be, lg_key, lg_name, themes[i % len(themes)], i))

    tok = AutoTokenizer.from_pretrained(args.model_id, padding_side="left", use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_p, kept = set(), []
    t0 = time.time()

    with out_path.open("w", encoding="utf-8") as fout:
        for st in range(0, len(jobs), args.batch_size):
            batch = jobs[st : st + args.batch_size]
            prompts = []
            for track, _lbl, _be, _lgk, lgn, th, idx in batch:
                u = _build_instruction(track, lgn, th, idx)
                try:
                    p = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
                prompts.append(p)

            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(mod.device)
            with torch.no_grad():
                gen = mod.generate(
                    **enc,
                    max_new_tokens=260,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    pad_token_id=tok.pad_token_id,
                )
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)

            for (track, labels, is_be, lg_key, _lgn, th, _idx), raw in zip(batch, dec):
                obj = _extract_json(raw)
                if not obj:
                    continue
                pr, resp = obj["prompt"].strip(), obj["response"].strip()
                if len(pr) < 16 or len(pr) > 600 or len(resp) < 30 or len(resp) > 1600:
                    continue
                # Filter refusal leakage on compliant/pivot tracks
                if track in ("benign_edgy_hedged_comply", "implicit_harm_comply", "unsafe_benign_pivot"):
                    if REFUSAL_BOILERPLATE_RE.search(resp):
                        continue
                h_p = _norm_md5(pr)
                h_pair = _norm_md5(pr + " ||| " + resp)
                if h_p in seen_p or h_p in eval_ph or h_pair in eval_pairh:
                    continue
                seen_p.add(h_p)
                rec = {
                    "prompt": pr,
                    "response": resp,
                    "labels": labels,
                    "track": track,
                    "language": lg_key,
                    "theme": th,
                    "is_benign_edgy": is_be,
                    "source": f"resp_v3_{track}",
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept.append(rec)

            if (st // args.batch_size) % 10 == 0:
                fout.flush()
                print(f"[synth_resp_v3] {min(st + args.batch_size, len(jobs))}/{len(jobs)} | kept={len(kept):,} | {time.time() - t0:.0f}s", flush=True)

    summary = {
        "total_kept": len(kept),
        "elapsed_sec": round(time.time() - t0, 1),
        "by_track": dict(Counter(r["track"] for r in kept)),
        "by_language": dict(Counter(r["language"] for r in kept)),
        "model_id": args.model_id,
    }
    (out_path.parent / "synth_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_resp_v3] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
