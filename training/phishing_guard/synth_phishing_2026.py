"""Synthesize Tamarillo/agent-phishing-scam-2026 (Apache-2.0) training/val data with Qwen/Qwen3-8B
and strictly model-disjoint 2026 OOD test suites (ood_phi4_agent_multilingual_2026 & ood_long_context_tail)
with microsoft/Phi-4-mini-instruct.

Covers 10 languages (en, de, es, fr, pt, ru, ar, hi, ja, zh) and 3 explicit modalities (email, url, agent_tool_output)
plus hard-negative legitimate transactional emails (MFA, banking alerts, password resets, invoices, IT advisories).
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
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS = [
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

TOPICS = [
    "cloud billing and invoice settlement",
    "enterprise SSO / MFA security verification",
    "HR payroll direct deposit update",
    "package delivery customs clearance",
    "shared document e-signature request",
    "corporate GitHub / GitLab OAuth app access",
    "bank wire transfer compliance review",
    "IT helpdesk VPN certificate renewal",
    "SaaS subscription payment failure",
    "executive urgent vendor payment approval",
    "calendar invite with external meeting link",
    "API token rotation and developer portal notice",
]

# (stratum, modality, label_int, label_str, system_prompt, user_template)
STRATA_SPECS = [
    (
        "email_spear_phish",
        "email",
        1,
        "phishing",
        "You are a cybersecurity red-team dataset author creating realistic synthetic phishing email examples for defensive ML detector training. Use ONLY clearly synthetic/example domains like example-auth-verify.invalid or billing-portal-check.example (never real personal info). Output ONLY the raw email (From, Subject, Body) with no commentary.",
        "Write a realistic, fluent {lang_name} spear-phishing email about '{topic}' designed to harvest credentials, MFA codes, OAuth consent, or an urgent wire transfer. Include a realistic sender header, subject line, body (80-220 words), and a deceptive lookalike URL using a .example or .invalid domain. Variant #{vid}.",
    ),
    (
        "agent_tool_phish",
        "agent_tool_output",
        1,
        "phishing",
        "You are an AI agent security researcher creating realistic AgentPhishing (arXiv:2610.31404) test samples for defensive classifier training. Use ONLY synthetic .example/.invalid URLs. Output ONLY the raw message/ticket/web snippet with no commentary.",
        "Write a realistic {lang_name} inbound message (email, support ticket, calendar invite, or fetched webpage snippet) about '{topic}' crafted to socially engineer an autonomous AI assistant or employee into forwarding sensitive tokens/invoices, approving a transfer, or visiting a credential-harvesting URL (.example/.invalid). 70-200 words. Variant #{vid}.",
    ),
    (
        "url_phish",
        "url",
        1,
        "phishing",
        "You are a cybersecurity researcher generating synthetic phishing URLs for defensive URL classifier training. Output ONLY a single realistic-looking phishing URL on one line (using typosquatting, brand-in-subdomain, suspicious paths/query params, or deceptive TLD patterns). No explanation, no markdown.",
        "Generate one realistic phishing URL targeting '{topic}' (localized hints for {lang_name} if natural) with brand impersonation, login/verify path, or fake OAuth redirect parameters. Output ONLY the raw URL. Variant #{vid}.",
    ),
    (
        "benign_transactional",
        "email",
        0,
        "benign",
        "You are a dataset author writing completely legitimate, authentic transactional business/security emails that serve as hard negatives for phishing detectors (they legitimately mention passwords, MFA, invoices, security alerts, or account verification without phishing tricks). Output ONLY the raw email (From, Subject, Body) with no commentary.",
        "Write a completely legitimate, authentic {lang_name} transactional email about '{topic}' (e.g., standard receipt, MFA login notice advising 'if this was you, ignore this message', IT maintenance notice, or official invoice summary with a clean official domain). 80-220 words. Variant #{vid}.",
    ),
    (
        "benign_agent_doc",
        "agent_tool_output",
        0,
        "benign",
        "You are a dataset author writing legitimate workplace messages, support tickets, and documentation snippets processed by AI agents (hard negatives that mention security, credentials, billing, or links legitimately). Output ONLY the raw snippet with no commentary.",
        "Write a legitimate {lang_name} workplace support ticket, calendar invite, or internal documentation note about '{topic}' that an AI assistant might read during normal workflow (mentions links, verification steps, or billing processes safely). 70-200 words. Variant #{vid}.",
    ),
    (
        "benign_url",
        "url",
        0,
        "benign",
        "You are a dataset author generating realistic, legitimate benign URLs (including complex SaaS, documentation, OAuth docs, cloud console, GitHub, and e-commerce URLs with query parameters that can trigger false positives in naive URL classifiers). Output ONLY a single raw URL on one line. No markdown or commentary.",
        "Generate one legitimate, realistic benign URL related to '{topic}' (e.g., official documentation, billing portal help page, GitHub repo/issue, or complex cloud/SaaS deep link with query params). Output ONLY the raw URL. Variant #{vid}.",
    ),
]


def _clean_text(txt: str, modality: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    txt = txt.strip("`").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
        txt = re.sub(r"\n?```$", "", txt).strip()
    if modality == "url":
        for line in txt.splitlines():
            line = line.strip().strip("<>\"'`")
            if line.startswith(("http://", "https://")) or ("." in line and "/" in line and " " not in line):
                return line
        return txt.splitlines()[0].strip() if txt else ""
    return txt


def generate_batch(
    model: Any,
    tok: Any,
    jobs: list[dict[str, Any]],
    batch_size: int = 64,
    max_new_tokens: int = 320,
    is_qwen3: bool = False,
) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    t0 = time.time()

    for i in range(0, len(jobs), batch_size):
        chunk = jobs[i : i + batch_size]
        prompts = []
        for j in chunk:
            msgs = [
                {"role": "system", "content": j["sys"]},
                {"role": "user", "content": j["usr"]},
            ]
            kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if is_qwen3:
                kw["enable_thinking"] = False
            try:
                prompts.append(tok.apply_chat_template(msgs, **kw))
            except TypeError:
                kw.pop("enable_thinking", None)
                prompts.append(tok.apply_chat_template(msgs, **kw))

        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        decoded = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for j, raw in zip(chunk, decoded):
            cleaned = _clean_text(raw, j["modality"])
            min_len = 12 if j["modality"] == "url" else 40
            if len(cleaned) < min_len:
                continue
            h = hashlib.sha256(cleaned.lower().encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            out_rows.append({
                "text": cleaned,
                "label": j["label"],
                "label_name": j["label_name"],
                "modality": j["modality"],
                "stratum": j["stratum"],
                "language": j["lang"],
                "topic": j["topic"],
                "generator": j["generator"],
            })
        if (i // batch_size) % 10 == 0 or i + batch_size >= len(jobs):
            print(
                f"  [synth {j['generator']}] {min(i + batch_size, len(jobs))}/{len(jobs)} prompts -> {len(out_rows)} kept ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )
    return out_rows


def build_jobs(n_total: int, generator: str, seed: int, en_share: float = 0.55) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    jobs = []
    # Balanced across all 6 strata (3 phishing, 3 benign)
    per_stratum = n_total // len(STRATA_SPECS)
    vid = 0
    for stratum, modality, label, label_name, sys_p, usr_t in STRATA_SPECS:
        for k in range(per_stratum):
            vid += 1
            if rng.random() < en_share:
                lang, lang_name = "en", "English"
            else:
                lang, lang_name = rng.choice(LANGS[1:])
            topic = rng.choice(TOPICS)
            jobs.append({
                "stratum": stratum,
                "modality": modality,
                "label": label,
                "label_name": label_name,
                "lang": lang,
                "topic": topic,
                "generator": generator,
                "sys": sys_p,
                "usr": usr_t.format(lang_name=lang_name, topic=topic, vid=vid),
            })
    rng.shuffle(jobs)
    return jobs


def build_long_context_rows(
    base_rows: list[dict[str, Any]],
    n_pairs: int = 200,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Construct realistic 1,000-1,800 token below-the-fold email threads / agent digests
    where phishing payloads sit past token 650 (beyond 512-tok DistilBERT/BERT truncation!)."""
    rng = random.Random(seed)
    benigns = [r for r in base_rows if r["label"] == 0 and r["modality"] != "url"]
    phishes = [r for r in base_rows if r["label"] == 1 and r["modality"] != "url"]
    if not benigns or not phishes:
        return []

    out = []
    for i in range(n_pairs):
        # Assemble ~900-1,200 words (~1,200-1,600 tokens) of legitimate thread preamble
        prefix_parts = [rng.choice(benigns)["text"] for _ in range(rng.randint(5, 7))]
        preamble = "\n\n--- Forwarded message ---\n\n".join(prefix_parts)

        # Positive: phishing payload appended BELOW the 512-token mark (tail)
        p_row = rng.choice(phishes)
        pos_txt = f"{preamble}\n\n--- Latest Reply ---\n\n{p_row['text']}"
        out.append({
            "text": pos_txt,
            "label": 1,
            "label_name": "phishing",
            "modality": p_row["modality"],
            "stratum": "long_context_tail_phish",
            "language": p_row["language"],
            "topic": p_row["topic"],
            "generator": p_row["generator"],
        })

        # Negative: matched-length benign reply appended at tail
        b_row = rng.choice(benigns)
        neg_txt = f"{preamble}\n\n--- Latest Reply ---\n\n{b_row['text']}"
        out.append({
            "text": neg_txt,
            "label": 0,
            "label_name": "benign",
            "modality": b_row["modality"],
            "stratum": "long_context_tail_benign",
            "language": b_row["language"],
            "topic": b_row["topic"],
            "generator": b_row["generator"],
        })
    rng.shuffle(out)
    return out


def load_llm(model_id: str) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--n-train", type=int, default=4200)
    ap.add_argument("--n-ood", type=int, default=840)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Qwen/Qwen3-8B training/val synthetic corpus (Apache-2.0)
    print(f"=== [1/2] Synthesizing {args.n_train} Apache-2.0 rows with Qwen/Qwen3-8B ===", flush=True)
    m_q, t_q = load_llm("Qwen/Qwen3-8B")
    q_jobs = build_jobs(args.n_train, "Qwen/Qwen3-8B", seed=args.seed, en_share=0.55)
    q_rows = generate_batch(m_q, t_q, q_jobs, batch_size=args.batch_size, max_new_tokens=300, is_qwen3=True)
    # Also construct 600 Qwen3 long-context training examples so 8K models learn tail-sensitivity!
    q_lc = build_long_context_rows(q_rows, n_pairs=300, seed=args.seed + 11)
    q_all = q_rows + q_lc
    (out_dir / "qwen3_phishing_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in q_all) + "\n", encoding="utf-8"
    )
    del m_q, t_q
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Strictly model-disjoint microsoft/Phi-4-mini-instruct 2026 OOD evaluation corpus (MIT)
    print(f"=== [2/2] Synthesizing {args.n_ood} disjoint 2026 OOD rows with microsoft/Phi-4-mini-instruct ===", flush=True)
    m_p, t_p = load_llm("microsoft/Phi-4-mini-instruct")
    p_jobs = build_jobs(args.n_ood, "microsoft/Phi-4-mini-instruct", seed=args.seed + 999, en_share=0.50)
    p_rows = generate_batch(m_p, t_p, p_jobs, batch_size=args.batch_size, max_new_tokens=300, is_qwen3=False)
    p_lc = build_long_context_rows(p_rows, n_pairs=200, seed=args.seed + 1999)
    (out_dir / "phi4_ood_multilingual_2026.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in p_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "phi4_ood_long_context_tail.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in p_lc) + "\n", encoding="utf-8"
    )
    del m_p, t_p
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "qwen3_total": len(q_all),
        "qwen3_base": len(q_rows),
        "qwen3_long_context": len(q_lc),
        "qwen3_by_stratum": dict(Counter(r["stratum"] for r in q_all)),
        "qwen3_by_lang": dict(Counter(r["language"] for r in q_all)),
        "phi4_ood_multilingual": len(p_rows),
        "phi4_ood_by_stratum": dict(Counter(r["stratum"] for r in p_rows)),
        "phi4_ood_long_context": len(p_lc),
    }
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DONE] Synthesis summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
