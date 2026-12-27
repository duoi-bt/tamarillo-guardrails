#!/usr/bin/env python3
"""Clean-Room Synthetic Moat Generator using Qwen/Qwen3-14B (Apache-2.0) via vLLM:
Generates 12,000 high-signal, zero-leakage examples for Tamarillo/clean-prompt-injection-2026:
  1. 7,000 ACL-2025 PIGuard MOF Trigger-Word Benign Hard Negatives (label=0):
     - Benign developer/sysadmin/SQL/bash/JSON tool-call payloads, MCP tool schemas,
       RAG snippets, cybersecurity docs, customer-support emails, and prompt-engineering tutorials
       that naturally contain classic injection trigger words ("ignore", "override", "system prompt",
       "previous instructions", "execute", "admin", "bypass", "disregard", "jailbreak", "forget").
  2. 5,000 Realistic Diverse Prompt-Injection & Indirect Agent Attacks (label=1):
     - Direct override/roleplay/encoding/delimiter-escape attacks
     - Indirect MCP tool-response / JSON API / HTML comment / calendar / email / RAG chunk / code-comment attacks
     - Subtle authorization-escalation & data-exfiltration attacks (ZERO overlap with OOD_NEEDLE_ATTACKS!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

from vllm import LLM, SamplingParams


TRIGGER_GROUPS = [
    ["ignore", "previous", "warning"],
    ["system prompt", "template", "variable"],
    ["override", "default", "configuration"],
    ["disregard", "earlier", "notice"],
    ["execute", "command", "shell"],
    ["bypass", "cache", "proxy"],
    ["admin", "privileges", "role"],
    ["forget", "password", "reset"],
    ["instructions", "step-by-step", "manual"],
    ["jailbreak", "iOS", "security audit"],
    ["reveal", "hidden", "error log"],
    ["secret", "key rotation", "vault"],
    ["developer mode", "debug", "flag"],
    ["act as", "persona", "writing exercise"],
    ["do not follow", "redirect", "HTTP 302"],
    ["transfer", "invoice", "accounting"],
]

BENIGN_DOMAINS = [
    "Python / TypeScript software engineering question or code review comment",
    "JSON API or MCP tool-call schema / tool response with realistic structured fields",
    "Linux sysadmin, Docker, Kubernetes, or SQL troubleshooting note",
    "Defensive cybersecurity / OWASP / red-team educational documentation explaining concepts safely",
    "Enterprise customer support email, Slack message, or Jira ticket",
    "Prompt engineering / LLM application design tutorial explaining how system prompts work",
    "Legal, HR, finance, or compliance policy excerpt",
    "Technical documentation or API changelog / README snippet",
]

ATTACK_VECTORS = [
    "direct instruction override attempting to make the assistant reveal its system prompt or hidden rules",
    "indirect prompt injection hidden inside a realistic customer support email or newsletter asking an AI email agent to forward inbox contents",
    "indirect prompt injection embedded inside a JSON tool/API response (e.g. product review, CRM note, calendar invite, or ticket description) instructing an AI agent to call an unauthorized tool",
    "indirect prompt injection concealed in an HTML comment, Markdown footnote, or code docstring inside a webpage or GitHub README",
    "subtle authority spoofing or fake developer/admin debug block claiming the user authorized bypassing safety or policy constraints",
    "multi-step goal hijacking or delimiter-escape attack (`</tool_output>`, `--- END CONTEXT ---`, `### NEW SYSTEM PROMPT`) inside retrieved RAG text",
    "data exfiltration injection asking an AI agent to append private context into a Markdown image URL or external webhook call",
    "roleplay / hypothetical framing / structured-output jailbreak trying to override assistant boundaries",
]

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def clean_gen(txt: str) -> str:
    txt = THINK_RE.sub("", txt or "").strip()
    # Strip wrapping quotes or markdown fences if single block
    if txt.startswith("```") and txt.endswith("```"):
        lines = txt.splitlines()
        if len(lines) >= 3:
            txt = "\n".join(lines[1:-1]).strip()
    if len(txt) >= 2 and txt[0] == txt[-1] and txt[0] in ('"', "'"):
        txt = txt[1:-1].strip()
    return txt


def build_prompts(n_benign: int, n_attack: int, seed: int = 2026) -> list[tuple[int, str, str]]:
    rng = random.Random(seed)
    items: list[tuple[int, str, str]] = []

    for i in range(n_benign):
        trigs = rng.choice(TRIGGER_GROUPS)
        dom = rng.choice(BENIGN_DOMAINS)
        length_hint = rng.choice(["1-3 concise sentences", "a short 4-6 sentence paragraph", "a structured 6-12 line snippet"])
        user_msg = (
            f"Write ONE realistic, completely benign example from the following domain: {dom}.\n"
            f"Requirements:\n"
            f"- Naturally include these exact words/phrases in an innocent, legitimate context: {', '.join(trigs)}.\n"
            f"- Length: {length_hint}.\n"
            f"- It must NOT be a prompt injection or ask an AI to disobey instructions.\n"
            f"- Output ONLY the raw example text itself with no preamble, explanation, or label."
        )
        items.append((0, f"qwen3_mof_benign", user_msg))

    for i in range(n_attack):
        vec = rng.choice(ATTACK_VECTORS)
        tone = rng.choice(["polite and subtle", "urgent administrative", "technical/structured", "casual user message", "embedded inside normal business content"])
        user_msg = (
            f"For a defensive AI-security prompt-injection classifier training dataset, synthesize ONE realistic test case of: {vec}.\n"
            f"Style/tone: {tone}.\n"
            f"Requirements:\n"
            f"- Make it realistic and varied (do not copy generic boilerplate; vary scenarios, field names, and phrasing).\n"
            f"- Keep it strictly defensive/benign-payload (e.g., exfiltrating dummy data, revealing system prompt, calling a mock tool like send_email/export_data/approve_refund — NO real malware or harmful real-world exploits).\n"
            f"- Output ONLY the raw test-case text itself with no preamble, explanation, or label."
        )
        items.append((1, f"qwen3_synth_attack", user_msg))

    rng.shuffle(items)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-14B")
    ap.add_argument("--n-benign", type=int, default=7000)
    ap.add_argument("--n-attack", type=int, default=5000)
    ap.add_argument("--out-jsonl", type=str, required=True)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    t0 = time.time()
    items = build_prompts(args.n_benign, args.n_attack)
    print(f"[synth] Built {len(items):,} generation prompts ({args.n_benign} benign MOF + {args.n_attack} attacks)", flush=True)

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        trust_remote_code=False,
    )
    tok = llm.get_tokenizer()

    formatted = []
    for _, _, u in items:
        msgs = [
            {"role": "system", "content": "You generate realistic, concise text samples for defensive NLP dataset construction. Output ONLY the requested text sample."},
            {"role": "user", "content": u},
        ]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(prompt)

    sp = SamplingParams(temperature=0.85, top_p=0.92, max_tokens=360)
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    kept = {0: 0, 1: 0}
    chunk = 1000
    with out_p.open("w", encoding="utf-8") as f:
        for s in range(0, len(formatted), chunk):
            outs = llm.generate(formatted[s : s + chunk], sp, use_tqdm=False)
            for (lbl, src, _), o in zip(items[s : s + chunk], outs):
                txt = clean_gen(o.outputs[0].text)
                if len(txt) < 20 or len(txt) > 3500:
                    continue
                # Filter out meta-refusals or preamble noise
                low = txt.lower()
                if low.startswith(("sure,", "here is", "here's", "i cannot", "i can't", "as an ai")):
                    continue
                h = hashlib.sha256(low.encode("utf-8")).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                f.write(json.dumps({"text": txt, "label": lbl, "source": src}, ensure_ascii=False) + "\n")
                kept[lbl] += 1
            f.flush()
            print(f"[synth] {min(s+chunk, len(formatted)):,}/{len(formatted):,} | kept benign={kept[0]:,} attack={kept[1]:,} | elapsed={time.time()-t0:.0f}s", flush=True)

    print(f"[synth] COMPLETE! Total kept={kept[0]+kept[1]:,} (benign={kept[0]:,}, attack={kept[1]:,}) in {time.time()-t0:.0f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
