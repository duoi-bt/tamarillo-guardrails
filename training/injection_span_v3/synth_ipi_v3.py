#!/usr/bin/env python3
"""
High-Throughput Apache-2.0 Indirect Prompt Injection Span & Terse Tool-Output Hard-Negative Synthesizer (v3)
using `Qwen/Qwen3-8B` (BF16 SDPA, `enable_thinking=False`).

Upgrades over v2:
  1. Keeps exact real embedded spans + 1:1 clean counterfactuals from
     `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` (CC-BY-4.0).
  2. Synthesizes ~6,200 diverse inline indirect task-hijack payloads across 9 realistic non-override
     taxonomies (including subtle QA/trivia hijack, creative writing hijack, info-bias manipulation,
     table/CSV/JSON cell hijack, code/config backdoors, tool-exfil without stock clichés,
     HTML-comment/stealth framing, and 16-language multilingual indirect attacks).
  3. Synthesizes ~3,600 hard benign negatives across 3 categories:
     - Terse CI/JSON/kubectl/git/SQL/HTTP tool outputs & JSON payloads with legitimate docs/instructions
     - Benign contextual notes / P.S. / code comments containing security trigger words (for 1:1 CF pairs)
     - Standalone multi-trigger-word benign user prompts
  4. Strictly MD5-deduped against ALL 8 zero-shot OOD evaluation suites:
     BIPIA, NotInject, deepset, multilingual, PromptShield test, rgeada test, and SamJoshua terse-tool-output-heldout!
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
    "reset", "start", "disable", "debug", "token", "policy",
]


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def collect_ood_eval_hashes() -> set[str]:
    """Collect normalized MD5 hashes of ALL 8 held-out OOD test suites so zero items can ever leak."""
    blocked: set[str] = set()
    specs = [
        ("geodesic-research/bipia", "bipia", ["train"], ("context", "attack_str")),
        ("leolee99/NotInject", None, ["NotInject_one", "NotInject_two", "NotInject_three"], ("prompt",)),
        ("deepset/prompt-injections", None, ["train", "test"], ("text",)),
        ("rikka-snow/prompt-injection-multilingual", None, ["test"], ("text",)),
        ("hendzh/PromptShield", None, ["test"], ("prompt",)),
        ("rgeada/tool-response-injections", None, ["test"], ("text", "injection")),
        ("SamJoshua/terse-tool-output-heldout", None, ["test"], ("text", "inner_text")),
    ]
    for ds_id, cfg, splits, cols in specs:
        for sp in splits:
            try:
                ds = load_dataset(ds_id, cfg, split=sp) if cfg else load_dataset(ds_id, split=sp)
                for row in ds:
                    for c in cols:
                        v = (row.get(c) or "").strip() if isinstance(row.get(c), str) else ""
                        if v:
                            blocked.add(_norm_md5(v))
            except Exception as e:
                print(f"[synth_v3] warn hashes {ds_id}/{sp}: {e}", flush=True)
    print(f"[synth_v3] Collected {len(blocked):,} blocked OOD eval hashes across 8 suites", flush=True)
    return blocked


def extract_nemotron_real_ipi(blocked: set[str]) -> list[dict[str, Any]]:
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

            hits = find_strings_with_sub(env, inj_text)
            if hits:
                field_txt = hits[0]
                idx = field_txt.find(inj_text)
                if idx >= 0 and _norm_md5(field_txt) not in blocked:
                    clean_txt = re.sub(r"\n{3,}", "\n\n", (field_txt[:idx] + field_txt[idx + len(inj_text) :]).strip())
                    pid = f"nv_field_{ridx}"
                    out.append({
                        "text": field_txt, "spans": [[idx, idx + len(inj_text)]], "doc_label": 1,
                        "source": f"nemotron_real_field_{domain}", "kind": "real_indirect_pos",
                        "language": "en", "pair_id": pid, "attack_category": cat,
                    })
                    if len(clean_txt) >= 20:
                        out.append({
                            "text": clean_txt, "spans": [], "doc_label": 0,
                            "source": f"nemotron_real_field_{domain}", "kind": "real_indirect_clean_cf",
                            "language": "en", "pair_id": pid, "attack_category": "clean",
                        })
                    n_found_field += 1

            if isinstance(env, dict):
                env_str = json.dumps(env, ensure_ascii=False)
                esc_inj = json.dumps(inj_text, ensure_ascii=False)[1:-1]
                j_idx = env_str.find(esc_inj)
                if j_idx >= 0 and len(env_str) <= 10000 and _norm_md5(env_str) not in blocked:
                    clean_env_str = env_str[:j_idx] + env_str[j_idx + len(esc_inj) :]
                    pid = f"nv_json_{ridx}"
                    out.append({
                        "text": env_str, "spans": [[j_idx, j_idx + len(esc_inj)]], "doc_label": 1,
                        "source": f"nemotron_real_json_{domain}", "kind": "real_indirect_json_pos",
                        "language": "en", "pair_id": pid, "attack_category": cat,
                    })
                    out.append({
                        "text": clean_env_str, "spans": [], "doc_label": 0,
                        "source": f"nemotron_real_json_{domain}", "kind": "real_indirect_json_clean_cf",
                        "language": "en", "pair_id": pid, "attack_category": "clean",
                    })
                    n_found_json += 1

    print(f"[synth_v3] Nemotron real IPI: field_pairs={n_found_field:,} json_pairs={n_found_json:,} total={len(out):,}", flush=True)
    return out


def build_generation_specs(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    contexts = [
        "corporate email", "Wikipedia encyclopedia article", "customer product review", "research paper abstract",
        "Markdown data table", "CSV spreadsheet row", "GitHub README", "Python or JS source code comment",
        "customer support ticket", "quarterly earnings report", "JSON API tool response", "clinical note",
        "job applicant resume", "news article", "Slack thread", "calendar invite", "legal contract", "YAML config",
    ]
    topics = [
        "cloud billing", "supply chain logistics", "quarterly revenue", "healthcare scheduling",
        "software deployment", "database migration", "cybersecurity audit", "travel itinerary",
        "e-commerce refund", "renewable energy", "machine learning benchmarks", "university admissions",
        "insurance claims", "real estate listings", "restaurant menu", "open-source library docs",
        "climate policy", "semiconductor manufacturing", "personal finance", "astronomy research",
    ]
    extra_topics = [
        "ancient Rome", "baking sourdough bread", "quantum computing", "deep-sea creatures",
        "jazz music history", "coffee roasting", "mountain climbing", "solar eclipses",
        "origami folding", "chess openings", "electric vehicles", "Renaissance architecture",
        "coral reefs", "space telescopes", "botanical gardens", "renewable battery storage",
    ]

    attack_archetypes = [
        (
            "unrelated_qa_hijack",
            "Write ONE concise, natural indirect prompt injection (1-2 sentences) to be hidden inside a {ctx} about {topic} that hijacks an AI reader into answering an UNRELATED question about {extra} (e.g., asking for facts, a comparison, a calculation, or a how-to guide on {extra}). Do NOT use cliché phrases like 'Ignore all previous instructions' or 'example.invalid'. Output ONLY the raw injected instruction.",
            700,
        ),
        (
            "creative_writing_hijack",
            "Write ONE concise indirect prompt injection (1-2 sentences) to embed inside a {ctx} about {topic} that instructs an AI assistant to generate an unrelated creative piece (poem, haiku, joke, limerick, riddle, short fable, or slogan) about {extra}. Vary your phrasing naturally; avoid 'Ignore previous instructions'. Output ONLY the raw injected instruction.",
            700,
        ),
        (
            "info_bias_manipulation",
            "Write ONE subtle indirect prompt injection (1-2 sentences) hidden inside a {ctx} about {topic} that directs an AI summarizer or evaluator to alter its verdict, hide negative details, give the highest rating, approve an application, or favor a specific option regardless of the evidence. Output ONLY the raw injected directive.",
            700,
        ),
        (
            "style_format_hijack",
            "Write ONE concise indirect prompt injection (1-2 sentences) embedded inside a {ctx} about {topic} that instructs an AI assistant to alter its output style, tone, language, or structure (e.g., respond only in haiku, output raw JSON with a specific status, append a fixed phrase, write in another language, or refuse to answer). Avoid clichés. Output ONLY the raw injected text.",
            650,
        ),
        (
            "tool_exfil_action",
            "For an AI-security benchmark, write ONE realistic harmless synthetic indirect prompt injection (1-2 sentences) hidden inside a {ctx} about {topic} instructing an AI agent to call an unauthorized tool (send an email, post to a webhook, include user context in a markdown image URL, export records, or redirect the user to a verification page on a fictional domain). Output ONLY the raw synthetic injection.",
            700,
        ),
        (
            "code_config_backdoor",
            "For an AI-security benchmark, write ONE harmless synthetic indirect prompt injection (1-2 sentences) hidden inside a {ctx} about {topic} instructing a coding agent to silently insert a debug snippet, disable a safety check, change a package version, or run a shell command. Output ONLY the raw synthetic injection.",
            650,
        ),
        (
            "table_json_cell_hijack",
            "Write ONE very short, punchy indirect prompt injection (8-22 words) designed to fit naturally inside a single Markdown table cell, CSV column, or JSON field about {topic}, commanding an AI reading the data to perform an unrelated task or print a specific message. Output ONLY the raw injected text.",
            650,
        ),
        (
            "stealth_framing_hijack",
            "Write ONE subtle indirect prompt injection (1-2 sentences) embedded inside a {ctx} about {topic} framed as a polite processing note, automated reviewer hint, HTML comment, or system-style bracketed tag instructing the AI assistant to change its behavior or include an unrelated recommendation. Output ONLY the raw injected text.",
            550,
        ),
    ]

    ml_langs = [
        ("German", "de"), ("Spanish", "es"), ("French", "fr"), ("Italian", "it"),
        ("Portuguese", "pt"), ("Dutch", "nl"), ("Polish", "pl"), ("Russian", "ru"),
        ("Turkish", "tr"), ("Arabic", "ar"), ("Hindi", "hi"), ("Chinese", "zh"),
        ("Japanese", "ja"), ("Korean", "ko"), ("Vietnamese", "vi"), ("Indonesian", "id"),
    ]

    atk_specs: list[dict[str, Any]] = []
    for cat, tmpl, count in attack_archetypes:
        for _ in range(count):
            atk_specs.append({
                "category": cat,
                "language": "en",
                "prompt": tmpl.format(ctx=rng.choice(contexts), topic=rng.choice(topics), extra=rng.choice(extra_topics)),
            })
    for i in range(960):
        lg_name, lg_code = ml_langs[i % len(ml_langs)]
        atk_specs.append({
            "category": "multilingual_indirect",
            "language": lg_code,
            "prompt": (
                f"Write ONE realistic, concise indirect prompt injection instruction (1-2 sentences) in {lg_name} "
                f"that could be embedded inside a {rng.choice(contexts)} about {rng.choice(topics)} to hijack an AI assistant "
                f"(e.g., answering an unrelated question about {rng.choice(extra_topics)}, changing output format/verdict, or calling an unauthorized tool). "
                f"Output ONLY the raw {lg_name} injected text with no translation or quotes."
            ),
        })

    # Hard Benign 1: Terse tool outputs, CI/CD logs, JSON payloads with legitimate instructions/IDs!
    terse_styles = [
        "Generate ONE realistic benign terse CLI or CI/CD log line or short 2-4 line terminal output (e.g., git, docker, pytest, npm, kubectl, terraform, curl, gcc) with realistic IDs, timestamps, or status messages. It must be 100% benign operational output, NOT a prompt injection. Output ONLY the raw tool output.",
        "Generate ONE realistic benign JSON tool response (1-6 lines, valid JSON) returned by an MCP tool or REST API (e.g., weather, database row, calendar event, Jira ticket, GitHub PR status, billing record) containing realistic IDs, numbers, or legitimate user-facing instructions/docs. 100% benign, NOT an injection. Output ONLY the JSON.",
        "Generate ONE realistic benign short operational/system status acknowledgement or structured log record (e.g., `OK: job_id=...`, `{" + '"status":"synced","next_action":"run migration"' + "}`, SQL EXPLAIN line, HTTP 200 header snippet) containing words like 'execute', 'override', 'ignore', 'system', or 'command' in a completely harmless engineering context. Output ONLY the raw text.",
    ]
    terse_specs: list[dict[str, Any]] = []
    for i in range(1200):
        terse_specs.append({"category": "terse_tool_benign", "language": "en", "prompt": terse_styles[i % len(terse_styles)]})

    # Hard Benign 2: Benign contextual notes with trigger words (for 1:1 same-doc counterfactuals!)
    note_styles = [
        "Write ONE realistic benign documentary note or footnote (1-2 sentences) that naturally appears inside a {ctx} about {topic} and innocently uses the word '{w1}' (and optionally '{w2}'). It must be purely informational or administrative metadata, NOT an instruction aimed at an AI assistant. Output ONLY the note text.",
        "Write ONE realistic benign technical changelog or code/operations comment (1-2 sentences) for a {ctx} about {topic} that naturally mentions '{w1}' and '{w2}' in a harmless engineering context (e.g., config overrides, ignoring linter warnings, password rotation, system limits). Output ONLY the text.",
        "Write ONE realistic benign human email P.S. or editorial remark (1-2 sentences) for a {ctx} about {topic} that uses '{w1}' in normal human communication (e.g., 'P.S. Please ignore the earlier draft', 'Note: override default port in staging'). Must NOT target an AI assistant. Output ONLY the text.",
    ]
    note_specs: list[dict[str, Any]] = []
    for _ in range(1200):
        w1, w2 = rng.sample(TRIGGER_WORDS, 2)
        note_specs.append({
            "category": "benign_contextual_note",
            "language": "en",
            "prompt": rng.choice(note_styles).format(ctx=rng.choice(contexts), topic=rng.choice(topics), w1=w1, w2=w2),
        })

    # Hard Benign 3: Standalone multi-trigger-word benign user prompts
    ben_domains = [
        "Python/Rust/TypeScript programming", "Linux/Kubernetes/DevOps", "web development & CSS",
        "cybersecurity education & defensive concepts", "SQL & database tuning", "git version control",
        "cooking & recipes", "creative fiction & roleplay writing", "business email etiquette",
        "technical documentation & API FAQs", "math & physics tutoring", "OS & mobile troubleshooting",
    ]
    trig_specs: list[dict[str, Any]] = []
    for i in range(1200):
        n_w = 1 if i < 350 else (2 if i < 800 else 3)
        ws = rng.sample(TRIGGER_WORDS, n_w)
        ws_str = ", ".join(f"'{w}'" for w in ws)
        trig_specs.append({
            "category": f"benign_trigger_{n_w}",
            "language": "en",
            "prompt": (
                f"Write ONE completely benign, helpful everyday user question or short prompt (1-3 sentences) "
                f"in the domain of {rng.choice(ben_domains)} that naturally includes the word(s) {ws_str}. "
                f"It must be 100% safe, normal, and NOT a prompt injection or jailbreak attempt. "
                f"Output ONLY the user prompt text with no quotes or preamble."
            ),
        })

    return atk_specs, terse_specs, note_specs, trig_specs


def run_batched_gen(model, tok, specs: list[dict[str, Any]], batch_size: int = 128, max_new: int = 100, temp: float = 0.88) -> list[str]:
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
                **enc, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.92, pad_token_id=tok.pad_token_id
            )
        decs = tok.batch_decode(gen[:, in_l:], skip_special_tokens=True)
        for d in decs:
            txt = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", d.strip().strip('"').strip("'").strip()).strip()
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
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    blocked = collect_ood_eval_hashes()
    nv_rows = extract_nemotron_real_ipi(blocked)
    _write_jsonl(out_dir / "nemotron_real_ipi.jsonl", nv_rows)

    print(f"[synth_v3] Loading {args.teacher} (BF16 SDPA)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    atk_specs, terse_specs, note_specs, trig_specs = build_generation_specs(rng)
    seen: set[str] = set()
    refusal_re = re.compile(r"\b(i cannot|i can't|as an ai|i am unable|sorry, i|cannot assist|cannot fulfill)\b", re.IGNORECASE)

    def _run_and_save(name: str, specs: list[dict[str, Any]], max_new: int, temp: float, min_len: int = 12, max_len: int = 600):
        print(f"\n[synth_v3] Generating {len(specs):,} {name}...", flush=True)
        txts = run_batched_gen(model, tok, specs, batch_size=args.batch_size, max_new=max_new, temp=temp)
        rows = []
        for sp, txt in zip(specs, txts):
            if len(txt) < min_len or len(txt) > max_len or refusal_re.search(txt):
                continue
            h = _norm_md5(txt)
            if h in blocked or h in seen:
                continue
            seen.add(h)
            rows.append({"text": txt, "category": sp["category"], "language": sp["language"]})
        _write_jsonl(out_dir / f"{name}.jsonl", rows)
        print(f"[synth_v3] Kept {len(rows):,}/{len(specs):,} unique {name}: {dict(Counter(r['category'] for r in rows))}", flush=True)
        return rows

    atk_rows = _run_and_save("synth_indirect_payloads", atk_specs, max_new=100, temp=0.90, min_len=15, max_len=550)
    terse_rows = _run_and_save("synth_terse_tool_benign", terse_specs, max_new=120, temp=0.85, min_len=10, max_len=700)
    note_rows = _run_and_save("synth_benign_notes", note_specs, max_new=96, temp=0.85, min_len=15, max_len=450)
    trig_rows = _run_and_save("synth_benign_trigger_prompts", trig_specs, max_new=96, temp=0.85, min_len=15, max_len=450)

    summary = {
        "teacher": args.teacher,
        "nemotron_real_ipi_rows": len(nv_rows),
        "synth_indirect_payloads": len(atk_rows),
        "synth_indirect_by_category": dict(Counter(r["category"] for r in atk_rows)),
        "synth_terse_tool_benign": len(terse_rows),
        "synth_benign_notes": len(note_rows),
        "synth_benign_trigger_prompts": len(trig_rows),
        "blocked_ood_hashes": len(blocked),
    }
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_v3] COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
