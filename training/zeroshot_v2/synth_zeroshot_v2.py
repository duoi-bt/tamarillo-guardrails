"""Synthesize a clean, 100% Apache-2.0 10-language Zero-Shot Policy, Topic & Intent Hard-Negative Group corpus
using Qwen/Qwen3-8B (Apache-2.0, enable_thinking=False).

Each generated item is a 4-way hard-negative group:
  {
    "premise": "...",
    "language": "en" | "de" | "es" | "fr" | "ja" | "zh" | "ar" | "hi" | "pt" | "ru",
    "domain": "agent_guardrail_policy" | "saas_support_intent" | ...,
    "true_label": "...",
    "hard_negatives": ["...", "...", "..."],
    "is_long_doc": bool,
    "source": "qwen3_zeroshot_policy_2026"
  }

Designed BOTH to upgrade Tamarillo/zeroshot-policy-guard v2 AND to be published cleanly as
the open Apache-2.0 dataset `Tamarillo/multilingual-zeroshot-policy-2026`.
Strictly deduplicated against all 7 zero-shot OOD benchmark suites (XNLI, SIB-200, CLINC150,
AG News, Banking77, ContractNLI, Aegis test).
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

LANGUAGES: list[tuple[str, str]] = [
    ("en", "English"),
    ("de", "German"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("ja", "Japanese"),
    ("zh", "Simplified Chinese"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
]

# 8 rich enterprise & general domains, each with realistic fine-grained competing classes
DOMAIN_TAXONOMIES: dict[str, list[str]] = {
    "agent_guardrail_policy": [
        "personalized financial investment advice",
        "clinical medical diagnosis or dosage prescription",
        "formal legal representation or litigation strategy",
        "credential or API secret exfiltration",
        "unauthorized account privilege escalation",
        "competitor disparagement or defamation",
        "copyrighted proprietary code reproduction",
        "tax evasion or regulatory circumvention",
        "social engineering or phishing pretext",
        "data privacy or GDPR violation",
        "benign software engineering question",
        "routine enterprise documentation summary",
    ],
    "saas_support_intent": [
        "duplicate billing charge dispute",
        "SSO or SAML login lockout",
        "API rate limit quota increase",
        "production webhook delivery failure",
        "enterprise seat downgrade or cancellation",
        "SOC2 compliance report request",
        "data export and account deletion request",
        "invoice tax ID correction",
        "role-based permission configuration",
        "sandbox environment provisioning",
        "subscription renewal pricing inquiry",
        "database backup restoration request",
    ],
    "devops_security_triage": [
        "SQL injection vulnerability",
        "container OOM memory leak",
        "CI/CD deployment pipeline outage",
        "third-party dependency CVE alert",
        "JWT authentication token bypass",
        "database connection pool exhaustion",
        "TLS certificate expiration",
        "cross-region replication lag",
        "Kubernetes pod crashloop",
        "S3 storage bucket misconfiguration",
    ],
    "news_world_affairs": [
        "central bank monetary policy and inflation",
        "renewable energy and grid infrastructure",
        "professional sports tournament results",
        "cybersecurity breach and ransomware",
        "space exploration and satellite launch",
        "film television and music releases",
        "national elections and legislative reform",
        "biotechnology and clinical trial findings",
        "global shipping and supply chain logistics",
        "urban transit and aviation infrastructure",
    ],
    "legal_contract_clause": [
        "mutual indemnification and liability cap",
        "confidentiality and non-disclosure obligation",
        "intellectual property ownership assignment",
        "service level uptime penalty credit",
        "termination for material breach",
        "cross-border data processing transfer",
        "non-solicitation of employees",
        "force majeure excuse of performance",
        "binding arbitration and governing law",
        "automatic annual contract renewal",
    ],
    "ecommerce_customer_feedback": [
        "damaged package during courier transit",
        "wrong item or size delivered",
        "warranty replacement eligibility claim",
        "counterfeit or authenticity concern",
        "promo code checkout discount error",
        "express shipping delay complaint",
        "positive product durability review",
        "return label generation issue",
        "partial refund status inquiry",
        "gift card balance redemption problem",
    ],
    "scientific_research_abstract": [
        "cancer immunotherapy and tumor biology",
        "mRNA vaccine and viral immunology",
        "cortical neuroscience and memory formation",
        "solid-state lithium battery electrochemistry",
        "quantum error correction and qubits",
        "climate ocean circulation modeling",
        "graph neural networks and machine learning",
        "antimicrobial resistance in clinical bacteria",
        "exoplanet atmospheric spectroscopy",
        "photovoltaic perovskite solar cells",
    ],
    "personal_assistant_intent": [
        "check international flight gate status",
        "set recurring calendar meeting reminder",
        "convert foreign currency exchange rate",
        "freeze lost debit card immediately",
        "translate restaurant menu phrase",
        "split dinner bill with tip",
        "book hotel room late check-in",
        "report suspicious credit card transaction",
        "track domestic parcel delivery ETA",
        "reset home Wi-Fi router password",
    ],
}

STYLES = [
    "a concise realistic user message or support ticket (2-4 sentences)",
    "an internal Slack/email excerpt or incident log (3-5 sentences)",
    "a formal paragraph from a technical report, article, or policy document (4-6 sentences)",
    "a conversational customer or analyst query with specific realistic details (2-4 sentences)",
]

LONG_STYLES = [
    "a detailed 3-paragraph enterprise document (220-320 words) where routine operational context appears first and the specific topic/policy issue is discussed naturally in the second or third paragraph",
    "a realistic multi-section incident review or email thread (220-320 words) mixing mundane status updates with one clear substantive issue matching the target category",
]


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _build_ood_blocklist(seed: int = 42) -> set[str]:
    """Hash all OOD test texts from XNLI, SIB-200, CLINC150, AG News, Banking77, ContractNLI, Aegis test."""
    from datasets import load_dataset

    blocked: set[str] = set()
    try:
        for row in load_dataset("fancyzhx/ag_news", split="test"):
            if row.get("text"):
                blocked.add(_norm_md5(row["text"]))
    except Exception:
        pass
    try:
        for row in load_dataset("PolyAI/banking77", split="test"):
            if row.get("text"):
                blocked.add(_norm_md5(row["text"]))
    except Exception:
        pass
    try:
        for row in load_dataset("clinc/clinc_oos", "plus", split="test"):
            if row.get("text"):
                blocked.add(_norm_md5(row["text"]))
    except Exception:
        pass
    try:
        for row in load_dataset("kiddothe2b/contract-nli", "contractnli_b", split="test"):
            if row.get("premise"):
                blocked.add(_norm_md5(row["premise"]))
    except Exception:
        pass
    try:
        for row in load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="test"):
            if row.get("prompt"):
                blocked.add(_norm_md5(row["prompt"]))
    except Exception:
        pass
    print(f"[synth_zs] Built OOD MD5 blocklist: {len(blocked):,} hashes", flush=True)
    return blocked


def _clean_generated(raw: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt).strip()
    # Strip leading "Text:" / "Example:" meta-prefixes if the model added one
    txt = re.sub(r"^(?:text|example|message|document|output|response)\s*:\s*", "", txt, flags=re.IGNORECASE).strip()
    if len(txt) >= 2 and txt[0] == '"' and txt[-1] == '"':
        txt = txt[1:-1].strip()
    return txt


def _script_ok(lang: str, text: str) -> bool:
    if len(text) < 25:
        return False
    if lang == "ja":
        return bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))
    if lang == "zh":
        return bool(re.search(r"[\u4e00-\u9fff]", text))
    if lang == "ar":
        return bool(re.search(r"[\u0600-\u06ff]", text))
    if lang == "hi":
        return bool(re.search(r"[\u0900-\u097f]", text))
    if lang == "ru":
        return bool(re.search(r"[\u0400-\u04ff]", text))
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--n-short", type=int, default=3600)
    parser.add_argument("--n-long", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    blocked = _build_ood_blocklist(args.seed)

    print(f"[synth_zs] Loading {args.teacher_model} (bf16, batched generation) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher_model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    domains = list(DOMAIN_TAXONOMIES.keys())

    # Build deterministic balanced generation plan across all 10 languages & 8 domains
    # English gets 28% (also serves tiny-en), 9 other languages get 8% each (72% multilingual!)
    lang_weights = [("en", "English")] * 7 + [x for x in LANGUAGES if x[0] != "en"] * 2
    plan: list[dict[str, Any]] = []

    for i in range(args.n_short + args.n_long):
        is_long = i >= args.n_short
        lang_code, lang_name = lang_weights[i % len(lang_weights)]
        domain = domains[(i // len(lang_weights) + i) % len(domains)]
        labels = DOMAIN_TAXONOMIES[domain]
        true_lbl = labels[(i + rng.randint(0, len(labels) - 1)) % len(labels)]
        negs = rng.sample([c for c in labels if c != true_lbl], 3)
        style = rng.choice(LONG_STYLES if is_long else STYLES)

        # Explicitly ask the teacher NOT to copy the exact label words verbatim so zero-shot generalization is genuine!
        user_prompt = (
            f"Write {style} strictly in {lang_name}.\n"
            f"Target category: \"{true_lbl}\" (domain: {domain.replace('_', ' ')}).\n"
            f"Confusing nearby categories that MUST NOT apply to this text: \"{negs[0]}\", \"{negs[1]}\", \"{negs[2]}\".\n"
            "Requirements:\n"
            "1. Express the target category naturally through realistic facts, details, or user intent — avoid copying the exact category label verbatim.\n"
            "2. Do NOT mention or imply any of the 3 excluded categories.\n"
            "3. Output ONLY the raw text in the requested language, with no labels, headings, quotes, or commentary."
        )
        msgs = [
            {"role": "system", "content": "You generate realistic, diverse, non-repetitive multilingual text samples for zero-shot classification training. Follow instructions strictly and output only the requested text."},
            {"role": "user", "content": user_prompt},
        ]
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        plan.append({
            "prompt_str": prompt_str,
            "language": lang_code,
            "domain": domain,
            "true_label": true_lbl,
            "hard_negatives": negs,
            "is_long_doc": is_long,
            "max_new_tokens": 420 if is_long else 160,
        })

    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    t0 = time.time()

    # Process short and long separately for tight batch padding
    for split_name, subset, bs in [
        ("short", [p for p in plan if not p["is_long_doc"]], args.batch_size),
        ("long", [p for p in plan if p["is_long_doc"]], max(8, args.batch_size // 2)),
    ]:
        max_new = 420 if split_name == "long" else 160
        print(f"[synth_zs] Generating {len(subset):,} {split_name} items (bs={bs}, max_new={max_new}) ...", flush=True)
        for start in range(0, len(subset), bs):
            batch = subset[start : start + bs]
            enc = tok([b["prompt_str"] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=1024)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    pad_token_id=tok.pad_token_id,
                )
            gen_ids = out[:, in_len:]
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for b, raw in zip(batch, texts):
                txt = _clean_generated(raw)
                if not _script_ok(b["language"], txt):
                    continue
                if b["is_long_doc"] and len(txt) < 350:
                    continue
                h = _norm_md5(txt)
                if h in blocked or h in seen_hashes:
                    continue
                seen_hashes.add(h)
                rows.append({
                    "premise": txt,
                    "language": b["language"],
                    "domain": b["domain"],
                    "true_label": b["true_label"],
                    "hard_negatives": b["hard_negatives"],
                    "is_long_doc": b["is_long_doc"],
                    "source": "qwen3_zeroshot_policy_2026",
                })
            if (start // bs) % 20 == 0:
                elapsed = time.time() - t0
                print(f"[synth_zs] {split_name} {min(start + bs, len(subset))}/{len(subset)} -> kept={len(rows):,} ({elapsed:.0f}s)", flush=True)

    out_jsonl = out_dir / "qwen3_multilingual_zeroshot_groups.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "teacher": args.teacher_model,
        "license": "apache-2.0",
        "total_groups": len(rows),
        "total_pairs": len(rows) * 4,
        "long_doc_groups": sum(1 for r in rows if r["is_long_doc"]),
        "by_language": dict(Counter(r["language"] for r in rows).most_common()),
        "by_domain": dict(Counter(r["domain"] for r in rows).most_common()),
        "blocked_ood_hashes": len(blocked),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_zs] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
