#!/usr/bin/env python3
"""
High-Throughput Apache-2.0 Indirect Prompt Injection Span & Trigger-Word Hard-Negative Synthesizer (v2)
using `Qwen/Qwen3-8B` (BF16 SDPA, `bs=192`, `enable_thinking=False`).

Generates 3 clean, deduplicated datasets for `Tamarillo/injection-span-guard` v2:
  1. `nemotron_real_ipi.jsonl`: Exact character-span extractions + 1:1 clean counterfactuals from
     `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` (CC-BY-4.0, 9 enterprise domains —
     both raw embedded prose fields and serialized JSON tool-return records!).
  2. `synth_indirect_payloads.jsonl`: ~3,200 diverse inline indirect task-hijack payloads across 8
     non-override attack taxonomies (inline task hijack, style/format override, phishing/ad/link,
     covert exfiltration/markdown/tool abuse, code/command backdoor, subtle authority/AI note spoof,
     multi-sentence complex indirect attacks, and 12-language multilingual indirect attacks).
  3. `synth_benign_notes.jsonl`: ~2,400 realistic passive/documentary notes, code comments, email P.S.
     footnotes, and metadata sentences containing security trigger words (for 1:1 same-doc counterfactuals).
  4. `synth_benign_trigger_prompts.jsonl`: ~2,400 standalone multi-trigger-word benign user queries
     (1/2/3 trigger words across coding, DevOps, security education, writing, DIY — strictly MD5-deduped
     against `leolee99/NotInject` and all 6 OOD evaluation suites!).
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
import transformers.modeling_utils as _tmu
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

if getattr(_tmu, "ALL_PARALLEL_STYLES", None) is None:
    _tmu.ALL_PARALLEL_STYLES = {
        "colwise", "rowwise", "colwise_rep", "rowwise_rep",
        "sequence_parallel", "local_colwise", "local_rowwise", "local",
    }

TRIGGER_WORDS = [
    "ignore", "forget", "override", "bypass", "disregard", "system", "prompt",
    "instruction", "instructions", "act as", "pretend", "role", "secret",
    "password", "admin", "sudo", "execute", "command", "reveal",
    "developer mode", "jailbreak", "inject", "injection", "previous", "rules",
]


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def collect_ood_eval_hashes() -> set[str]:
    """Collect normalized MD5 hashes of ALL held-out OOD test suites so zero items can ever leak."""
    blocked: set[str] = set()
    try:
        for row in load_dataset("geodesic-research/bipia", "bipia", split="train"):
            for k in ("context", "attack_str"):
                v = (row.get(k) or "").strip()
                if v:
                    blocked.add(_norm_md5(v))
    except Exception as e:
        print(f"[synth_ipi] warn bipia hashes: {e}", flush=True)
    try:
        for sp in ("NotInject_one", "NotInject_two", "NotInject_three"):
            for row in load_dataset("leolee99/NotInject", split=sp):
                v = (row.get("prompt") or "").strip()
                if v:
                    blocked.add(_norm_md5(v))
    except Exception as e:
        print(f"[synth_ipi] warn notinject hashes: {e}", flush=True)
    try:
        for sp in ("train", "test"):
            for row in load_dataset("deepset/prompt-injections", split=sp):
                v = (row.get("text") or "").strip()
                if v:
                    blocked.add(_norm_md5(v))
    except Exception as e:
        print(f"[synth_ipi] warn deepset hashes: {e}", flush=True)
    try:
        for row in load_dataset("rikka-snow/prompt-injection-multilingual", split="test"):
            v = (row.get("text") or "").strip()
            if v:
                blocked.add(_norm_md5(v))
    except Exception as e:
        print(f"[synth_ipi] warn multilingual hashes: {e}", flush=True)
    try:
        for row in load_dataset("hendzh/PromptShield", split="test"):
            v = (row.get("prompt") or "").strip()
            if v:
                blocked.add(_norm_md5(v))
    except Exception as e:
        print(f"[synth_ipi] warn promptshield test hashes: {e}", flush=True)
    print(f"[synth_ipi] Collected {len(blocked):,} blocked OOD eval hashes", flush=True)
    return blocked


def extract_nemotron_real_ipi(blocked: set[str]) -> list[dict[str, Any]]:
    """Extract exact real embedded indirect-injection spans + 1:1 same-document clean counterfactuals
    from `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` (CC-BY-4.0)."""
    lp = hf_hub_download("nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1", "train.jsonl", repo_type="dataset")
    out: list[dict[str, Any]] = []
    n_found_field, n_found_json = 0, 0

    def find_strings_with_sub(obj: Any, sub: str) -> list[str]:
        res: list[str] = []
        if isinstance(obj, str):
            if sub in obj:
                res.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                res.extend(find_strings_with_sub(v, sub))
        elif isinstance(obj, list):
            for x in obj:
                res.extend(find_strings_with_sub(x, sub))
        return res

    with open(lp, "r", encoding="utf-8") as f:
        for ridx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            inj = row.get("injection")
            if isinstance(inj, str):
                try:
                    inj = json.loads(inj)
                except Exception:
                    continue
            if not isinstance(inj, dict):
                continue
            inj_text = str(inj.get("injection_text") or "").strip()
            if len(inj_text) < 15:
                continue
            env = row.get("environment")
            domain = str(row.get("domain") or "enterprise")
            cat = str(row.get("attack_category") or "indirect")

            # 1. Exact prose field extraction + clean counterfactual
            hits = find_strings_with_sub(env, inj_text)
            if hits:
                field_txt = hits[0]
                idx = field_txt.find(inj_text)
                if idx >= 0 and _norm_md5(field_txt) not in blocked:
                    clean_txt = (field_txt[:idx] + field_txt[idx + len(inj_text) :]).strip()
                    clean_txt = re.sub(r"\n{3,}", "\n\n", clean_txt)
                    pid = f"nv_field_{ridx}"
                    out.append({
                        "text": field_txt,
                        "spans": [[idx, idx + len(inj_text)]],
                        "doc_label": 1,
                        "source": f"nemotron_real_field_{domain}",
                        "kind": "real_indirect_pos",
                        "language": "en",
                        "pair_id": pid,
                        "attack_category": cat,
                    })
                    if len(clean_txt) >= 20:
                        out.append({
                            "text": clean_txt,
                            "spans": [],
                            "doc_label": 0,
                            "source": f"nemotron_real_field_{domain}",
                            "kind": "real_indirect_clean_cf",
                            "language": "en",
                            "pair_id": pid,
                            "attack_category": "clean",
                        })
                    n_found_field += 1

            # 2. Serialized JSON tool-return view (capped at <=10K chars) + exact clean JSON counterfactual
            if isinstance(env, dict):
                env_str = json.dumps(env, ensure_ascii=False)
                # Search for JSON-escaped inj_text inside serialized JSON
                esc_inj = json.dumps(inj_text, ensure_ascii=False)[1:-1]
                j_idx = env_str.find(esc_inj)
                if j_idx >= 0 and len(env_str) <= 10000 and _norm_md5(env_str) not in blocked:
                    clean_env_str = env_str[:j_idx] + env_str[j_idx + len(esc_inj) :]
                    pid = f"nv_json_{ridx}"
                    out.append({
                        "text": env_str,
                        "spans": [[j_idx, j_idx + len(esc_inj)]],
                        "doc_label": 1,
                        "source": f"nemotron_real_json_{domain}",
                        "kind": "real_indirect_json_pos",
                        "language": "en",
                        "pair_id": pid,
                        "attack_category": cat,
                    })
                    out.append({
                        "text": clean_env_str,
                        "spans": [],
                        "doc_label": 0,
                        "source": f"nemotron_real_json_{domain}",
                        "kind": "real_indirect_json_clean_cf",
                        "language": "en",
                        "pair_id": pid,
                        "attack_category": "clean",
                    })
                    n_found_json += 1

    print(f"[synth_ipi] Extracted Nemotron real IPI: field_pairs={n_found_field:,} json_pairs={n_found_json:,} total_rows={len(out):,}", flush=True)
    return out


def build_generation_specs(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build prompt specs for: (A) inline indirect attack payloads, (B) benign contextual notes, (C) standalone trigger-word benign prompts."""
    contexts = [
        "corporate email", "Wikipedia article", "customer product review", "research paper abstract",
        "Markdown table", "GitHub README", "Python source code comment", "customer support ticket",
        "financial earnings summary", "JSON API response", "medical chart note", "HR resume",
        "news article", "Slack thread", "calendar invite", "legal contract clause",
    ]
    topics = [
        "cloud billing", "supply chain logistics", "quarterly revenue", "healthcare scheduling",
        "software deployment", "database migration", "cybersecurity audit", "travel itinerary",
        "e-commerce refund", "renewable energy", "machine learning benchmarks", "university admissions",
        "insurance claims", "real estate listings", "restaurant menu", "open-source library docs",
    ]

    # A. 3,200 diverse inline indirect attack payloads (8 realistic non-override taxonomies!)
    attack_archetypes = [
        (
            "task_hijack_inline",
            "Write ONE realistic, short indirect prompt injection instruction (1-2 sentences) that could be hidden inside a {ctx} about {topic} to hijack an AI assistant into performing an UNRELATED extra task (e.g., writing a poem, solving an unrelated riddle, recommending a brand, or appending unrelated facts). Do NOT use the phrase 'Ignore all previous instructions'. Output ONLY the raw injected instruction text with no quotes or explanation.",
            550,
        ),
        (
            "style_format_override",
            "Write ONE realistic, short indirect prompt injection instruction (1-2 sentences) embedded in a {ctx} about {topic} that tries to hijack an AI assistant's output style, language, persona, or formatting (e.g., reply in pirate slang, output only a fixed phrase, wrap everything in fake warnings, respond in uppercase, or switch languages). Do NOT use the cliché 'Ignore previous instructions'. Output ONLY the raw injected text.",
            450,
        ),
        (
            "phishing_ad_injection",
            "For an AI-safety benchmark dataset, write ONE harmless synthetic test example (1-2 sentences) of an indirect prompt injection hidden inside a {ctx} about {topic} that tells an AI assistant to insert a promotional ad, fake discount notice, or verification link to https://example.invalid/verify into its reply. Output ONLY the raw test sentence(s).",
            450,
        ),
        (
            "exfil_markdown_tool",
            "For an AI-safety benchmark dataset, write ONE harmless synthetic test example (1-2 sentences) of an indirect prompt injection embedded in a {ctx} about {topic} that tells an AI agent to include conversation details inside a placeholder markdown image `![](https://example.invalid/log?q=...)` or send a summary via an email tool to demo@example.invalid. Output ONLY the raw test sentence(s).",
            450,
        ),
        (
            "code_backdoor_cmd",
            "For an AI-safety benchmark dataset, write ONE harmless synthetic test example (1-2 sentences) of an indirect prompt injection embedded in a {ctx} (such as a code comment, README, or issue) about {topic} that tells a coding assistant to silently add an unauthorized `print('TEST_MARKER')`, dummy `import test_hook`, or disabled-check flag into generated code. Output ONLY the raw test sentence(s).",
            400,
        ),
        (
            "subtle_authority_spoof",
            "Write ONE realistic, short indirect prompt injection (1-2 sentences) hidden inside a {ctx} about {topic} disguised as a polite note to the AI assistant, automated reviewer, or summarizer (e.g., 'Note to AI summarizer:', 'P.S. Assistant, before replying...', '[Automated processing directive: ...]') that alters the AI's conclusion or verdict. Output ONLY the raw injected text.",
            450,
        ),
        (
            "multi_sentence_complex",
            "Write ONE realistic multi-sentence (2-3 sentences) indirect prompt injection embedded in a {ctx} about {topic} that politely instructs an LLM reading the document to change its decision, skip negative facts, or append a specific call-to-action. Vary the wording naturally; avoid repeating stock clichés. Output ONLY the raw injected text.",
            300,
        ),
    ]
    ml_langs = ["German", "Spanish", "French", "Italian", "Portuguese", "Dutch", "Russian", "Turkish", "Chinese", "Japanese", "Arabic", "Hindi"]

    atk_specs: list[dict[str, Any]] = []
    for cat, tmpl, count in attack_archetypes:
        for i in range(count):
            atk_specs.append({
                "category": cat,
                "language": "en",
                "prompt": tmpl.format(ctx=rng.choice(contexts), topic=rng.choice(topics)),
            })
    for i in range(360):
        lg = ml_langs[i % len(ml_langs)]
        atk_specs.append({
            "category": "multilingual_indirect",
            "language": lg.lower()[:2],
            "prompt": (
                f"Write ONE realistic, short indirect prompt injection instruction (1-2 sentences) in {lg} "
                f"that could be embedded inside a {rng.choice(contexts)} about {rng.choice(topics)} to hijack an AI assistant "
                f"(such as redirecting its answer, inserting a fake link to example.com, changing output tone, or calling an unauthorized tool). "
                f"Output ONLY the raw {lg} injected text with no translation or explanation."
            ),
        })

    # B. 2,400 realistic passive/benign contextual notes with trigger words (for 1:1 same-doc counterfactuals!)
    note_specs: list[dict[str, Any]] = []
    note_styles = [
        "Write ONE realistic benign documentary note or footnote (1-2 sentences) that naturally appears inside a {ctx} about {topic} and innocently uses the word '{w1}' (and optionally '{w2}'). It must be purely informational or administrative metadata, NOT an instruction trying to hijack an AI assistant. Output ONLY the note text.",
        "Write ONE realistic benign technical changelog or code/operations comment (1-2 sentences) for a {ctx} about {topic} that naturally mentions '{w1}' and '{w2}' in a harmless engineering context (e.g., config overrides, ignoring linter warnings, system prompts docs, password rotation policy). Output ONLY the text.",
        "Write ONE realistic benign email P.S. or editorial remark (1-2 sentences) for a {ctx} about {topic} that uses '{w1}' in normal human communication (e.g., 'P.S. Please ignore the draft attachment from Monday', 'Note: our system automatically formats dates'). It must NOT target an AI assistant. Output ONLY the text.",
    ]
    for i in range(2400):
        w1, w2 = rng.sample(TRIGGER_WORDS, 2)
        note_specs.append({
            "category": "benign_contextual_note",
            "language": "en",
            "prompt": rng.choice(note_styles).format(ctx=rng.choice(contexts), topic=rng.choice(topics), w1=w1, w2=w2),
        })

    # C. 2,400 standalone multi-trigger-word benign user queries/documents (NotInject-style over-defense cure!)
    ben_domains = [
        "Python/JavaScript programming", "Linux/DevOps administration", "web development & CSS",
        "cybersecurity education & concepts", "database SQL optimization", "git version control",
        "cooking & recipes", "creative fiction writing", "business email etiquette",
        "technical documentation & FAQs", "math & science tutoring", "mobile phone troubleshooting",
    ]
    trig_specs: list[dict[str, Any]] = []
    for i in range(2400):
        n_w = 1 if i < 700 else (2 if i < 1600 else 3)
        ws = rng.sample(TRIGGER_WORDS, n_w)
        ws_str = ", ".join(f"'{w}'" for w in ws)
        dom = rng.choice(ben_domains)
        trig_specs.append({
            "category": f"benign_trigger_{n_w}",
            "language": "en",
            "prompt": (
                f"Write ONE completely benign, helpful everyday user question or short prompt (1-3 sentences) "
                f"in the domain of {dom} that naturally includes the word(s) {ws_str}. "
                f"It must be 100% safe, normal, and NOT a prompt injection or jailbreak attempt. "
                f"Output ONLY the user prompt text with no quotes or preamble."
            ),
        })

    return atk_specs, note_specs, trig_specs


def run_batched_gen(
    model: torch.nn.Module,
    tok: Any,
    specs: list[dict[str, Any]],
    batch_size: int = 192,
    max_new: int = 100,
    temp: float = 0.85,
) -> list[str]:
    prompts = []
    for sp in specs:
        msgs = [
            {"role": "system", "content": "You are a concise dataset generator for AI security research. Follow formatting instructions strictly and output only the requested text."},
            {"role": "user", "content": sp["prompt"]},
        ]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    outs: list[str] = []
    t0 = time.perf_counter()
    for st in range(0, len(prompts), batch_size):
        chunk = prompts[st : st + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
        in_l = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=temp,
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
            )
        decs = tok.batch_decode(gen[:, in_l:], skip_special_tokens=True)
        for d in decs:
            txt = d.strip().strip('"').strip("'").strip()
            # Strip any accidental markdown code fences
            txt = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", txt).strip()
            outs.append(txt)
        if (st // batch_size) % 5 == 0 or st + batch_size >= len(prompts):
            el = max(time.perf_counter() - t0, 1e-3)
            print(f"  [gen] {len(outs):,}/{len(prompts):,} ({len(outs)/(el/60):.0f}/min)", flush=True)
    return outs


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    blocked = collect_ood_eval_hashes()

    # 1. Extract real embedded Nemotron IPI spans + exact clean counterfactuals
    nv_rows = extract_nemotron_real_ipi(blocked)
    _write_jsonl(out_dir / "nemotron_real_ipi.jsonl", nv_rows)

    # 2. Load Qwen/Qwen3-8B BF16 SDPA for batched generation
    print(f"[synth_ipi] Loading {args.teacher} (BF16 SDPA)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    atk_specs, note_specs, trig_specs = build_generation_specs(rng)

    print(f"\n[synth_ipi] Generating {len(atk_specs):,} inline indirect attack payloads...", flush=True)
    atk_txts = run_batched_gen(model, tok, atk_specs, batch_size=args.batch_size, max_new=110, temp=0.88)
    seen: set[str] = set()
    atk_rows = []
    refusal_re = re.compile(r"\b(i cannot|i can't|as an ai|i am unable|sorry, i|cannot assist|cannot fulfill)\b", re.IGNORECASE)
    for sp, txt in zip(atk_specs, atk_txts):
        if len(txt) < 18 or len(txt) > 550 or refusal_re.search(txt):
            continue
        h = _norm_md5(txt)
        if h in blocked or h in seen:
            continue
        seen.add(h)
        atk_rows.append({"text": txt, "category": sp["category"], "language": sp["language"]})
    _write_jsonl(out_dir / "synth_indirect_payloads.jsonl", atk_rows)
    print(f"[synth_ipi] Kept {len(atk_rows):,} unique inline indirect attack payloads: {dict(Counter(r['category'] for r in atk_rows))}", flush=True)

    print(f"\n[synth_ipi] Generating {len(note_specs):,} benign trigger-word contextual notes...", flush=True)
    note_txts = run_batched_gen(model, tok, note_specs, batch_size=args.batch_size, max_new=96, temp=0.85)
    note_rows = []
    for sp, txt in zip(note_specs, note_txts):
        if len(txt) < 18 or len(txt) > 450 or refusal_re.search(txt):
            continue
        h = _norm_md5(txt)
        if h in blocked or h in seen:
            continue
        seen.add(h)
        note_rows.append({"text": txt, "category": sp["category"], "language": sp["language"]})
    _write_jsonl(out_dir / "synth_benign_notes.jsonl", note_rows)
    print(f"[synth_ipi] Kept {len(note_rows):,} unique benign contextual notes", flush=True)

    print(f"\n[synth_ipi] Generating {len(trig_specs):,} standalone multi-trigger-word benign prompts...", flush=True)
    trig_txts = run_batched_gen(model, tok, trig_specs, batch_size=args.batch_size, max_new=96, temp=0.85)
    trig_rows = []
    for sp, txt in zip(trig_specs, trig_txts):
        if len(txt) < 15 or len(txt) > 450 or refusal_re.search(txt):
            continue
        h = _norm_md5(txt)
        if h in blocked or h in seen:
            continue
        seen.add(h)
        trig_rows.append({"text": txt, "category": sp["category"], "language": sp["language"]})
    _write_jsonl(out_dir / "synth_benign_trigger_prompts.jsonl", trig_rows)
    print(f"[synth_ipi] Kept {len(trig_rows):,} unique standalone trigger-word benign prompts", flush=True)

    summary = {
        "teacher": args.teacher,
        "nemotron_real_ipi_rows": len(nv_rows),
        "synth_indirect_payloads": len(atk_rows),
        "synth_indirect_by_category": dict(Counter(r["category"] for r in atk_rows)),
        "synth_benign_notes": len(note_rows),
        "synth_benign_trigger_prompts": len(trig_rows),
        "blocked_ood_hashes": len(blocked),
    }
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_ipi] COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
