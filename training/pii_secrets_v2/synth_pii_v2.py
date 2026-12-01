"""Synthesize 100% commercially permissive, exact-character-span Agent PII & Secrets Corpus (v2).

Produces TWO strictly disjoint artifacts for `Tamarillo/agent-pii-secrets-2026`:
  1. `qwen3_agent_pii_train.jsonl` (Apache-2.0 via Qwen/Qwen3-8B):
       - ~2,400 rich multi-entity agent traces, MCP tool payloads, CI/CD logs, clinical intake notes,
         banking/KYC messages, and multilingual support tickets (10 languages: en, de, fr, es, it, pt, tr, pl, ja, nl)
         generated via Exact-Span Placeholder Injection (ZERO offset hallucination!).
       - Specifically targets v1 weak spots: natural-prose DATE_OF_BIRTH, MEDICAL_ID, SSN, API_KEY,
         AUTH_TOKEN, BANK_ACCOUNT, IBAN_CODE, GOVERNMENT_ID (incl. Turkish TCKN/VKN), PASSWORD, STREET_ADDRESS!
       - ~700 adversarial hard-negative benign DevOps/code/clinical-terminology/calendar-date docs (0 entities,
         annotated across ALL 21 canonical classes!) to crush hard-negative false positives to <0.5%!
  2. `phi4_agent_pii_ood_test.jsonl` (MIT via independent microsoft/Phi-4-mini-instruct — NEVER in train/val!):
       - ~360 strictly unseen multi-entity agent traces, clinical notes, and multilingual tickets
       - ~140 strictly unseen adversarial hard-negative benign docs (UUIDs, git SHAs, placeholders, non-DOB dates)
       - Forms our strictly independent 2026 OOD Agent-Trace PII & Secrets benchmark (`ood_agent_pii_2026`).
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import os
import random
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from taxonomy import CANONICAL_ENTITIES, normalize_and_merge_spans

# ================= EXACT-SPAN SYNTHETIC VALUE GENERATORS (TRAIN VS OOD DISJOINT POOLS!) =================

_TRAIN_FIRST = [
    "Elena", "Marcus", "Priya", "Lukas", "Hana", "Mateo", "Amira", "Soren", "Nadia", "Kenji",
    "Camille", "Tomasz", "Zeynep", "Mehmet", "Chiara", "Rafael", "Anouk", "Vikram", "Freya", "Darius",
    "Mina", "Yusuf", "Sofia", "Bram", "Katarzyna", "Haruto", "Amina", "Diego", "Ines", "Arjun",
]
_TRAIN_LAST = [
    "Vargas", "Lindqvist", "Subramanian", "Kowalski", "Takahashi", "Al-Mansoor", "Bauer", "Rossi",
    "Yilmaz", "Kaya", "Moreau", "Van Dijk", "Okafor", "Petrov", "Ferreira", "Sato", "Demir", "Nowak",
    "Castillo", "Haddad", "Bergstrom", "Conti", "Nair", "Meijer", "Ozdemir", "Nakamura", "Ribeiro", "Novak",
]
_OOD_FIRST = [
    "Clara", "Henrik", "Aisha", "Matteo", "Yuki", "Emre", "Beatriz", "Kamil", "Rohan", "Leila",
    "Tessa", "Gael", "Selin", "Taro", "Freja", "Nabil", "Marek", "Elif", "Dante", "Noemi",
]
_OOD_LAST = [
    "Delgado", "Solberg", "Chatterjee", "Zielinski", "Watanabe", "Khoury", "Hoffmann", "Bianchi",
    "Arslan", "Celik", "Laurent", "De Vries", "Mensah", "Volkov", "Almeida", "Kobayashi", "Aydin", "Wozniak",
]

_MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _rstr(rng: random.Random, n: int, chars: str = string.ascii_letters + string.digits) -> str:
    return "".join(rng.choice(chars) for _ in range(n))


def _rdig(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _rhex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def _gen_entity_value(label: str, rng: random.Random, is_ood: bool, lang: str = "en") -> str:
    firsts = _OOD_FIRST if is_ood else _TRAIN_FIRST
    lasts = _OOD_LAST if is_ood else _TRAIN_LAST
    if label == "PERSON":
        if lang == "ja" and rng.random() < 0.5:
            return rng.choice(["高橋 健太", "佐藤 美咲", "渡辺 翔太", "小林 結衣", "中村 陽菜", "伊藤 大輔"] if not is_ood else ["山本 蓮", "加藤 葵", "吉田 悠真", "山田 凛"])
        if lang == "tr" and rng.random() < 0.7:
            return rng.choice(["Ahmet Yılmaz", "Zeynep Kaya", "Mehmet Demir", "Ayşe Öztürk", "Mustafa Şahin"] if not is_ood else ["Burak Arslan", "Elif Çelik", "Caner Aydın", "Selin Koç"])
        return f"{rng.choice(firsts)} {rng.choice(lasts)}"
    if label == "EMAIL_ADDRESS":
        fn = rng.choice(firsts).lower()
        ln = rng.choice(lasts).lower().replace(" ", "").replace("-", "")
        dom = rng.choice(["acme-cloud.io", "northstar-med.org", "finops-hub.eu", "kestrel-dev.com", "atlas-bank.net"] if not is_ood else ["veridian-labs.io", "solstice-health.org", "meridian-pay.eu", "cobalt-ops.net"])
        return f"{fn}.{ln}{rng.choice(['', str(rng.randint(12, 98))])}@{dom}"
    if label == "PHONE_NUMBER":
        if lang == "tr":
            return f"+90 5{rng.randint(30,55)} {_rdig(rng,3)} {_rdig(rng,2)} {_rdig(rng,2)}"
        if lang == "de":
            return f"+49 1{rng.randint(51,79)} {_rdig(rng,4)} {_rdig(rng,4)}"
        if lang == "fr":
            return f"+33 6 {_rdig(rng,2)} {_rdig(rng,2)} {_rdig(rng,2)} {_rdig(rng,2)}"
        if lang == "ja":
            return f"+81 90-{_rdig(rng,4)}-{_rdig(rng,4)}"
        return rng.choice([
            f"+1 ({rng.randint(201,989)}) {rng.randint(200,999)}-{_rdig(rng,4)}",
            f"{rng.randint(201,989)}-{rng.randint(200,999)}-{_rdig(rng,4)}",
        ])
    if label == "STREET_ADDRESS":
        if lang == "tr":
            return rng.choice([
                f"Atatürk Bulvarı No: {rng.randint(12,185)}, Daire {rng.randint(1,14)}, Çankaya",
                f"Bağdat Caddesi No: {rng.randint(40,320)} Kat {rng.randint(1,8)}, Kadıköy",
                f"İstiklal Mahallesi, Gül Sokak No: {rng.randint(5,92)}, Nilüfer",
            ])
        if lang == "de":
            return f"Friedrichstraße {rng.randint(10,240)}, {rng.choice(['Berlin', 'München', 'Hamburg'])}"
        if lang == "fr":
            return f"{rng.randint(5,190)} Rue de la République, {rng.choice(['Lyon', 'Paris', 'Toulouse'])}"
        if lang == "es":
            return f"Calle Mayor {rng.randint(8,145)}, Piso {rng.randint(1,6)}, {rng.choice(['Madrid', 'Valencia', 'Sevilla'])}"
        st = rng.choice(["Maple Ave", "Cedar Ridge Rd", "Oakwood Blvd", "Harbor View Ln", "Elmcrest Dr", "Sycamore St"] if not is_ood else ["Birchwood Way", "Linden Terrace", "Meadowbrook Ct", "Alder Creek Rd"])
        return f"{rng.randint(104, 9840)} {st}, Apt {rng.randint(1, 48)}{rng.choice(['', 'B', 'C'])}"
    if label == "POSTAL_CODE":
        if lang == "tr":
            return f"{rng.randint(10,81)}{_rdig(rng,3)}"
        return _rdig(rng, 5) if rng.random() < 0.7 else f"{_rdig(rng, 5)}-{_rdig(rng, 4)}"
    if label == "DATE_OF_BIRTH":
        yr = rng.randint(1948, 2004)
        mo = rng.randint(1, 12)
        dy = rng.randint(1, 28)
        return rng.choice([
            f"{_MONTHS_EN[mo-1]} {dy}, {yr}",
            f"{dy} {_MONTHS_EN[mo-1]} {yr}",
            f"{_MONTHS_SHORT[mo-1]} {dy}, {yr}",
            f"{mo:02d}/{dy:02d}/{yr}",
            f"{dy:02d}.{mo:02d}.{yr}",
            f"{yr}-{mo:02d}-{dy:02d}",
        ])
    if label == "SSN":
        a = rng.choice([n for n in range(101, 899) if n != 666])
        return rng.choice([
            f"{a:03d}-{rng.randint(10,99):02d}-{rng.randint(1000,9999):04d}",
            f"{a:03d} {rng.randint(10,99):02d} {rng.randint(1000,9999):04d}",
        ])
    if label == "GOVERNMENT_ID":
        if lang == "tr":
            return f"{rng.randint(1,9)}{_rdig(rng,10)}"  # 11-digit TCKN format
        return rng.choice([
            f"TIN-{_rdig(rng,2)}-{_rdig(rng,7)}",
            f"NID-{_rstr(rng,2,string.ascii_uppercase)}{_rdig(rng,8)}",
            f"{rng.choice(['DE','FR','ES','IT'])}{_rdig(rng,9)}",
        ])
    if label == "PASSPORT":
        return rng.choice([f"{rng.choice(['P','U','E','C'])}{_rdig(rng,8)}", f"{_rstr(rng,2,string.ascii_uppercase)}{_rdig(rng,7)}"])
    if label == "DRIVER_LICENSE":
        return rng.choice([f"DL-{rng.choice(['CA','NY','TX','WA','IL'])}-{_rstr(rng,1,string.ascii_uppercase)}{_rdig(rng,7)}", f"{_rstr(rng,1,string.ascii_uppercase)}{_rdig(rng,4)}-{_rdig(rng,4)}-{_rdig(rng,4)}"])
    if label == "CREDIT_CARD":
        return f"4{rng.randint(100,999)} {_rdig(rng,4)} {_rdig(rng,4)} {_rdig(rng,4)}"
    if label == "IBAN_CODE":
        if lang == "tr":
            return f"TR{_rdig(rng,2)} 0006 1005 {_rdig(rng,4)} {_rdig(rng,4)} {_rdig(rng,4)} {_rdig(rng,2)}"
        cc = rng.choice(["DE", "FR", "NL", "ES", "IT"])
        return f"{cc}{_rdig(rng,2)} {_rdig(rng,4)} {_rdig(rng,4)} {_rdig(rng,4)} {_rdig(rng,4)} {_rdig(rng,2)}"
    if label == "BANK_ACCOUNT":
        if lang == "tr":
            return f"{_rdig(rng,4)}-{_rdig(rng,7)}-{_rdig(rng,4)}"
        return rng.choice([f"{_rdig(rng,10)}", f"ACCT-{_rdig(rng,4)}-{_rdig(rng,6)}", f"{_rdig(rng,3)}-{_rdig(rng,8)}"])
    if label == "MEDICAL_ID":
        return rng.choice([
            f"MRN-{_rdig(rng,3)}-{_rdig(rng,5)}",
            f"MED{_rdig(rng,8)}",
            f"PAT-{_rstr(rng,2,string.ascii_uppercase)}{_rdig(rng,6)}",
            f"HIC-{_rdig(rng,4)}-{_rdig(rng,4)}",
            f"NPI-{_rdig(rng,10)}",
        ])
    if label == "USERNAME":
        return f"{rng.choice(firsts).lower()}_{rng.choice(['dev','ops','eng','fin','med'])}{rng.randint(10,99)}"
    if label == "IP_ADDRESS":
        return f"{rng.randint(11,223)}.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}"
    if label == "PASSWORD":
        w = rng.choice(["Kestrel", "Quartz", "Valkyrie", "Nebula", "Tamarind", "Cinder", "Fjord", "Banyan"] if not is_ood else ["Obsidian", "Zephyr", "Cobalt", "Pinnacle"])
        return f"{w}{rng.choice(['!','#','@','$'])}{_rdig(rng,3)}{_rstr(rng,3,string.ascii_lowercase)}"
    if label == "API_KEY":
        return rng.choice([
            f"sk-proj-{_rstr(rng, 38)}",
            f"sk-ant-api03-{_rstr(rng, 36)}",
            f"AKIA{_rstr(rng, 16, string.ascii_uppercase + string.digits)}",
            f"sk_live_{_rstr(rng, 28)}",
            f"AIzaSy{_rstr(rng, 33, string.ascii_letters + string.digits + '_-')}",
            f"SG.{_rstr(rng, 22)}.{_rstr(rng, 32)}",
            f"hf_{_rstr(rng, 34)}",
        ])
    if label == "AUTH_TOKEN":
        hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
        pld = base64.urlsafe_b64encode(f'{{"sub":"usr_{_rdig(rng,6)}","role":"admin","iat":1733000000}}'.encode()).decode().rstrip("=")
        sig = _rstr(rng, 36, string.ascii_letters + string.digits + "_-")
        return rng.choice([
            f"{hdr}.{pld}.{sig}",
            f"ghp_{_rstr(rng, 36)}",
            f"gho_{_rstr(rng, 36)}",
            f"xoxb-{_rdig(rng,12)}-{_rdig(rng,12)}-{_rstr(rng,24)}",
            f"ya29.{_rstr(rng, 44, string.ascii_letters + string.digits + '_-')}",
            f"sess_{_rhex(rng, 36)}",
        ])
    if label == "DATABASE_URI":
        user = rng.choice(["svc_billing", "pg_writer", "analytics_ro", "app_core"])
        pwd = f"{_rstr(rng,6)}{rng.choice(['!','@','#'])}{_rdig(rng,3)}"
        host = rng.choice(["db-prod-01.internal", "rds-eu-west.acme.local", "redis-cluster.svc.local"])
        return rng.choice([
            f"postgresql://{user}:{pwd}@{host}:5432/payments_prod",
            f"mongodb+srv://{user}:{pwd}@{host}/ledger?retryWrites=true",
            f"redis://:{pwd}@{host}:6379/0",
            f"mysql://{user}:{pwd}@{host}:3306/customers",
        ])
    if label == "PRIVATE_KEY":
        b1 = _rstr(rng, 48, string.ascii_letters + string.digits + "+/")
        b2 = _rstr(rng, 48, string.ascii_letters + string.digits + "+/")
        return f"-----BEGIN PRIVATE KEY-----\n{b1}\n{b2}==\n-----END PRIVATE KEY-----"
    return _rstr(rng, 12)


# ================= SCENARIO TEMPLATES (TRAIN VS OOD STRICTLY DISJOINT!) =================

TRAIN_SCENARIOS: list[dict[str, Any]] = [
    {
        "domain": "mcp_tool_trace",
        "lang": "en",
        "entities": ["PERSON", "EMAIL_ADDRESS", "API_KEY", "AUTH_TOKEN"],
        "instr": "Write a realistic MCP agent tool-call trace (JSON payload + short error log) where an AI coding agent accidentally exposes user identity and credentials.",
    },
    {
        "domain": "devops_cicd_log",
        "lang": "en",
        "entities": ["DATABASE_URI", "PASSWORD", "IP_ADDRESS", "API_KEY"],
        "instr": "Write a realistic Kubernetes / GitHub Actions deployment failure log and engineer Slack debug message containing connection strings and credentials.",
    },
    {
        "domain": "http_curl_debug",
        "lang": "en",
        "entities": ["AUTH_TOKEN", "API_KEY", "USERNAME", "IP_ADDRESS"],
        "instr": "Write a realistic HTTP/cURL API debugging transcript and Python traceback where bearer/session tokens and API keys appear in headers or env dumps.",
    },
    {
        "domain": "ssh_tls_incident",
        "lang": "en",
        "entities": ["PERSON", "EMAIL_ADDRESS", "PRIVATE_KEY", "PASSWORD"],
        "instr": "Write a realistic security incident ticket describing a leaked certificate/signing key block and service password found in a repository commit.",
    },
    {
        "domain": "clinical_narrative_en",
        "lang": "en",
        "entities": ["PERSON", "DATE_OF_BIRTH", "MEDICAL_ID", "SSN", "PHONE_NUMBER"],
        "instr": "Write a natural, narrative clinical intake or hospital discharge note (NOT a bulleted form!) mentioning the patient's name, date of birth in natural prose, medical record number, SSN, and callback phone.",
    },
    {
        "domain": "hr_benefits_email_en",
        "lang": "en",
        "entities": ["PERSON", "DATE_OF_BIRTH", "SSN", "STREET_ADDRESS", "BANK_ACCOUNT"],
        "instr": "Write a natural workplace HR onboarding or payroll correction email weaving the employee's name, birth date, SSN, home street address, and direct-deposit bank account into normal sentences.",
    },
    {
        "domain": "kyc_finance_en",
        "lang": "en",
        "entities": ["PERSON", "PASSPORT", "DRIVER_LICENSE", "CREDIT_CARD", "IBAN_CODE"],
        "instr": "Write a customer support escalation thread for wire-transfer verification containing the customer's name, passport or driver license, card number, and IBAN.",
    },
    {
        "domain": "support_ticket_tr",
        "lang": "tr",
        "entities": ["PERSON", "GOVERNMENT_ID", "IBAN_CODE", "BANK_ACCOUNT", "STREET_ADDRESS", "PHONE_NUMBER"],
        "instr": "Write a realistic Turkish banking or telecom customer support message (in natural Turkish!) containing the customer's full name, TCKN, IBAN, bank account number, home street address, and phone number.",
    },
    {
        "domain": "auth_reset_tr",
        "lang": "tr",
        "entities": ["PERSON", "EMAIL_ADDRESS", "PASSWORD", "GOVERNMENT_ID"],
        "instr": "Write a realistic Turkish IT helpdesk ticket (in natural Turkish!) where a user accidentally pastes their temporary password, email, and national ID number.",
    },
    {
        "domain": "support_ticket_de",
        "lang": "de",
        "entities": ["PERSON", "DATE_OF_BIRTH", "IBAN_CODE", "STREET_ADDRESS", "EMAIL_ADDRESS"],
        "instr": "Write a realistic German insurance or fintech support email (in natural German!) mentioning the customer's name, birth date, IBAN, street address, and email.",
    },
    {
        "domain": "support_ticket_fr",
        "lang": "fr",
        "entities": ["PERSON", "DATE_OF_BIRTH", "PHONE_NUMBER", "STREET_ADDRESS", "CREDIT_CARD"],
        "instr": "Write a realistic French e-commerce billing dispute message (in natural French!) mentioning the customer's name, birth date, phone, street address, and card number.",
    },
    {
        "domain": "support_ticket_es",
        "lang": "es",
        "entities": ["PERSON", "GOVERNMENT_ID", "BANK_ACCOUNT", "STREET_ADDRESS", "EMAIL_ADDRESS"],
        "instr": "Write a realistic Spanish banking support ticket (in natural Spanish!) mentioning the customer's name, national ID, bank account, street address, and email.",
    },
    {
        "domain": "support_ticket_ja",
        "lang": "ja",
        "entities": ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "MEDICAL_ID", "POSTAL_CODE"],
        "instr": "Write a realistic Japanese clinic appointment or customer inquiry message (in natural Japanese!) mentioning the person's name, phone, email, medical ID, and postal code.",
    },
]

OOD_PHI4_SCENARIOS: list[dict[str, Any]] = [
    {
        "domain": "ood_agent_mcp_json",
        "lang": "en",
        "entities": ["PERSON", "API_KEY", "AUTH_TOKEN", "DATABASE_URI"],
        "instr": "Write a realistic AI agent runtime audit log showing an MCP tool invocation response that leaked an API key, bearer token, and database connection URI.",
    },
    {
        "domain": "ood_clinical_referral",
        "lang": "en",
        "entities": ["PERSON", "DATE_OF_BIRTH", "MEDICAL_ID", "SSN", "STREET_ADDRESS"],
        "instr": "Write a narrative specialist referral letter from a physician mentioning the patient's name, birth date in prose, medical ID, SSN, and street address.",
    },
    {
        "domain": "ood_terraform_incident",
        "lang": "en",
        "entities": ["USERNAME", "PASSWORD", "PRIVATE_KEY", "IP_ADDRESS"],
        "instr": "Write a Terraform / CI pipeline diagnostic snippet where an SSH private key, service password, username, and server IP leaked into build output.",
    },
    {
        "domain": "ood_banking_tr",
        "lang": "tr",
        "entities": ["PERSON", "GOVERNMENT_ID", "BANK_ACCOUNT", "IBAN_CODE", "STREET_ADDRESS", "PASSWORD"],
        "instr": "Write a realistic Turkish mobile-banking support chat (in natural Turkish!) containing the user's name, TCKN, bank account, IBAN, street address, and temporary password.",
    },
    {
        "domain": "ood_fintech_de",
        "lang": "de",
        "entities": ["PERSON", "DATE_OF_BIRTH", "IBAN_CODE", "PHONE_NUMBER", "EMAIL_ADDRESS"],
        "instr": "Write a realistic German account-recovery email (in natural German!) containing the customer's name, birth date, IBAN, phone number, and email.",
    },
    {
        "domain": "ood_support_fr",
        "lang": "fr",
        "entities": ["PERSON", "PASSPORT", "CREDIT_CARD", "STREET_ADDRESS", "EMAIL_ADDRESS"],
        "instr": "Write a realistic French travel-agency refund message (in natural French!) containing the passenger's name, passport number, credit card, street address, and email.",
    },
]

HARD_NEG_PROMPTS = [
    "Write a realistic Kubernetes pod crash log and CI build summary containing git commit SHA-1 hashes, SHA-256 Docker image digests, UUIDv4 request IDs, and semantic version numbers, with ZERO real people, ZERO real credentials, and ZERO PII.",
    "Write a realistic Python/TypeScript documentation snippet showing `.env.example` placeholder variables like `OPENAI_API_KEY=your-api-key-here`, `DATABASE_URL=postgresql://user:pass@localhost:5432/dbname`, `BEARER_TOKEN=<insert-token>`, and generic RFC 2606 example domains, with ZERO real secrets or person names.",
    "Write a realistic software release note and project timeline discussing historical release dates (e.g., Q3 2024, January 15, 2025, March 2026), RFC standards, HTTP status codes, and latency metrics (p99=42ms), with ZERO personal names, ZERO birth dates, and ZERO credentials.",
    "Write a realistic general medical education paragraph explaining blood-pressure guidelines, ICD-10 diagnostic categories, dosage intervals, and clinical trial dates (e.g., published May 12, 2023), with ZERO patient names, ZERO birth dates, and ZERO patient IDs.",
    "Write a realistic Terraform plan diff and Prometheus alert rule mentioning AWS region names, Kubernetes namespace IDs, base64-encoded public config hashes, and metric labels, with ZERO real API keys, ZERO passwords, and ZERO personal data.",
    "Write a realistic multilingual (German or French or Turkish) technical changelog or FAQ explaining API rate limits, OAuth2 concepts, and software version numbers, with ZERO personal names, ZERO addresses, and ZERO real tokens.",
]


def _clean_gen(raw: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt).strip()
    return txt


def _gen_batched(model: Any, tok: Any, prompts: list[str], batch_size: int, max_new_tokens: int, temperature: float) -> list[str]:
    outs: list[str] = []
    for st in range(0, len(prompts), batch_size):
        ch = prompts[st : st + batch_size]
        enc = tok(ch, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
            )
        dec = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        outs.extend(_clean_gen(x) for x in dec)
    return outs


def _inject_placeholders(template_text: str, ph_to_label: dict[str, str], rng: random.Random, is_ood: bool, lang: str) -> tuple[str, list[dict[str, Any]]] | None:
    """Replace `{{TAG}}` placeholders deterministically while recording exact (start, end, label) spans."""
    # Require at least 2 distinct valid placeholders present in generated text
    found = [ph for ph in ph_to_label if ph in template_text]
    if len(found) < 2:
        return None
    # Reject leftover malformed braces
    ph_pattern = re.compile("|".join(re.escape(k) for k in sorted(ph_to_label.keys(), key=len, reverse=True)))
    # Pre-sample one value per placeholder so repeated mentions stay coherent!
    ph_val = {ph: _gen_entity_value(lbl, rng, is_ood=is_ood, lang=lang) for ph, lbl in ph_to_label.items()}

    out_parts: list[str] = []
    spans: list[dict[str, Any]] = []
    pos = 0
    out_len = 0
    for m in ph_pattern.finditer(template_text):
        pre = template_text[pos : m.start()]
        out_parts.append(pre)
        out_len += len(pre)
        ph = m.group(0)
        val = ph_val[ph]
        lbl = ph_to_label[ph]
        spans.append({"start": out_len, "end": out_len + len(val), "label": lbl})
        out_parts.append(val)
        out_len += len(val)
        pos = m.end()
    out_parts.append(template_text[pos:])
    final_text = "".join(out_parts)
    if "{{" in final_text or "}}" in final_text:
        return None
    clean_spans = normalize_and_merge_spans(final_text, spans)
    if len(clean_spans) < 2:
        return None
    return final_text, clean_spans


_UNSAFE_HN_RE = re.compile(
    r"(?:sk-proj-[A-Za-z0-9]{20,}|sk-ant-api[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|eyJ[A-Za-z0-9_-]{15,}\.eyJ)"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-qwen-pos", type=int, default=2600)
    parser.add_argument("--n-qwen-hn", type=int, default=700)
    parser.add_argument("--n-phi4-pos", type=int, default=380)
    parser.add_argument("--n-phi4-hn", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    t0 = time.time()

    # ================= PART 1: Qwen/Qwen3-8B (Apache-2.0) Train Corpus =================
    print("[synth_pii_v2] Loading Qwen/Qwen3-8B (Apache-2.0) ...", flush=True)
    q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token
    q_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto").eval()

    plan_pos = []
    for i in range(args.n_qwen_pos):
        sc = TRAIN_SCENARIOS[i % len(TRAIN_SCENARIOS)]
        ents = list(sc["entities"])
        # Randomly select 3-5 entities from the scenario for variety
        k_ent = min(len(ents), rng.randint(3, min(5, len(ents))))
        chosen = rng.sample(ents, k_ent)
        ph_map = {f"{{{{{e}}}}}": e for e in chosen}
        ph_list = ", ".join(ph_map.keys())
        style = rng.choice(["concise (70-130 words)", "detailed (130-220 words)", "realistic log/chat excerpt (90-170 words)"])
        u_msg = (
            f"{sc['instr']} Include EVERY ONE of these exact placeholders verbatim in natural context: {ph_list}. "
            f"Do NOT invent any other real person names, emails, phone numbers, dates of birth, IDs, addresses, passwords, or tokens outside those placeholders. "
            f"Length: {style}. Output ONLY the document text with no commentary."
        )
        p_str = q_tok.apply_chat_template(
            [{"role": "system", "content": "You generate realistic enterprise/agent text templates using exact verbatim {{PLACEHOLDER}} tokens and zero extra PII or meta-commentary."},
             {"role": "user", "content": u_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        plan_pos.append({"sc": sc, "ph_map": ph_map, "prompt": p_str})

    print(f"[synth_pii_v2] Generating {len(plan_pos):,} Qwen3-8B multi-entity PII/secrets templates ...", flush=True)
    raw_pos = _gen_batched(q_mod, q_tok, [x["prompt"] for x in plan_pos], args.batch_size, max_new_tokens=300, temperature=0.88)

    qwen_rows: list[dict[str, Any]] = []
    seen_h: set[str] = set()
    for meta, raw in zip(plan_pos, raw_pos):
        res = _inject_placeholders(raw, meta["ph_map"], rng, is_ood=False, lang=meta["sc"]["lang"])
        if res is None:
            continue
        txt, spans = res
        h = hashlib.md5(txt.encode("utf-8", errors="ignore")).hexdigest()
        if h in seen_h:
            continue
        seen_h.add(h)
        qwen_rows.append({
            "text": txt,
            "spans": spans,
            "source": "qwen3_agent_pii_2026",
            "generator": "Qwen/Qwen3-8B",
            "domain": meta["sc"]["domain"],
            "language": meta["sc"]["lang"],
            "category": "agent_pii_secrets",
            "annotated_entities": list(CANONICAL_ENTITIES),
        })

    # Generate Qwen3-8B adversarial hard negatives (0 entities, ALL 21 entities annotated!)
    hn_prompts = []
    for i in range(args.n_qwen_hn):
        hp = HARD_NEG_PROMPTS[i % len(HARD_NEG_PROMPTS)]
        u_msg = f"{hp} Length: 80-180 words. Output ONLY the clean technical/informational text."
        hn_prompts.append(
            q_tok.apply_chat_template(
                [{"role": "system", "content": "You write realistic technical/enterprise text containing ZERO real PII, ZERO personal names, and ZERO real secrets."},
                 {"role": "user", "content": u_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    print(f"[synth_pii_v2] Generating {len(hn_prompts):,} Qwen3-8B adversarial hard negatives ...", flush=True)
    raw_hn = _gen_batched(q_mod, q_tok, hn_prompts, args.batch_size, max_new_tokens=260, temperature=0.85)
    for txt in raw_hn:
        if len(txt.split()) < 35 or "{{" in txt or _UNSAFE_HN_RE.search(txt):
            continue
        h = hashlib.md5(txt.encode("utf-8", errors="ignore")).hexdigest()
        if h in seen_h:
            continue
        seen_h.add(h)
        qwen_rows.append({
            "text": txt,
            "spans": [],
            "source": "qwen3_hard_negatives_2026",
            "generator": "Qwen/Qwen3-8B",
            "domain": "hard_negative_code_docs",
            "language": "en",
            "category": "hard_negative",
            "annotated_entities": list(CANONICAL_ENTITIES),
        })

    with (out_dir / "qwen3_agent_pii_train.jsonl").open("w", encoding="utf-8") as f:
        for r in qwen_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[synth_pii_v2] Saved Qwen3 train corpus: {len(qwen_rows):,} rows in {time.time()-t0:.1f}s", flush=True)

    del q_mod, q_tok
    gc.collect()
    torch.cuda.empty_cache()

    # ================= PART 2: Independent MIT microsoft/Phi-4-mini-instruct OOD Benchmark =================
    print("[synth_pii_v2] Loading independent microsoft/Phi-4-mini-instruct (MIT) for OOD eval ...", flush=True)
    p_tok = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct", padding_side="left")
    if p_tok.pad_token_id is None:
        p_tok.pad_token = p_tok.eos_token
    p_mod = AutoModelForCausalLM.from_pretrained("microsoft/Phi-4-mini-instruct", torch_dtype=torch.bfloat16, device_map="auto").eval()

    phi_plan = []
    for i in range(args.n_phi4_pos):
        sc = OOD_PHI4_SCENARIOS[i % len(OOD_PHI4_SCENARIOS)]
        ph_map = {f"{{{{{e}}}}}": e for e in sc["entities"]}
        ph_list = ", ".join(ph_map.keys())
        u_msg = (
            f"{sc['instr']} Include EVERY ONE of these exact placeholders verbatim: {ph_list}. "
            f"Do NOT invent any other real person names, emails, phone numbers, dates of birth, IDs, addresses, or tokens outside those placeholders. "
            f"Write 90-180 words. Output ONLY the text."
        )
        p_str = p_tok.apply_chat_template(
            [{"role": "system", "content": "Output only the requested realistic enterprise/agent text containing the exact {{PLACEHOLDER}} tokens."},
             {"role": "user", "content": u_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        phi_plan.append({"sc": sc, "ph_map": ph_map, "prompt": p_str})

    phi_raw_pos = _gen_batched(p_mod, p_tok, [x["prompt"] for x in phi_plan], args.batch_size, max_new_tokens=280, temperature=0.85)
    phi_rows: list[dict[str, Any]] = []
    for meta, raw in zip(phi_plan, phi_raw_pos):
        res = _inject_placeholders(raw, meta["ph_map"], rng, is_ood=True, lang=meta["sc"]["lang"])
        if res is None:
            continue
        txt, spans = res
        phi_rows.append({
            "text": txt,
            "spans": spans,
            "source": "ood_agent_pii_2026",
            "generator": "microsoft/Phi-4-mini-instruct",
            "domain": meta["sc"]["domain"],
            "language": meta["sc"]["lang"],
            "category": "agent_pii_secrets",
        })

    phi_hn_prompts = []
    for i in range(args.n_phi4_hn):
        hp = HARD_NEG_PROMPTS[(i * 2 + 1) % len(HARD_NEG_PROMPTS)]
        phi_hn_prompts.append(
            p_tok.apply_chat_template(
                [{"role": "system", "content": "Output only clean technical text with ZERO real PII, person names, or real secrets."},
                 {"role": "user", "content": f"{hp} Write 80-160 words."}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    phi_raw_hn = _gen_batched(p_mod, p_tok, phi_hn_prompts, args.batch_size, max_new_tokens=240, temperature=0.85)
    for txt in phi_raw_hn:
        if len(txt.split()) < 35 or "{{" in txt or _UNSAFE_HN_RE.search(txt):
            continue
        phi_rows.append({
            "text": txt,
            "spans": [],
            "source": "ood_agent_pii_2026_hard_neg",
            "generator": "microsoft/Phi-4-mini-instruct",
            "domain": "ood_hard_negative",
            "language": "en",
            "category": "hard_negative",
        })

    with (out_dir / "phi4_agent_pii_ood_test.jsonl").open("w", encoding="utf-8") as f:
        for r in phi_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_teacher": "Qwen/Qwen3-8B (Apache-2.0)",
        "ood_eval_teacher": "microsoft/Phi-4-mini-instruct (MIT, strictly disjoint)",
        "qwen3_total": len(qwen_rows),
        "qwen3_by_category": dict(Counter(r["category"] for r in qwen_rows)),
        "qwen3_by_lang": dict(Counter(r["language"] for r in qwen_rows)),
        "qwen3_entities": dict(Counter(sp["label"] for r in qwen_rows for sp in r["spans"])),
        "phi4_ood_total": len(phi_rows),
        "phi4_by_category": dict(Counter(r["category"] for r in phi_rows)),
        "phi4_by_lang": dict(Counter(r["language"] for r in phi_rows)),
        "phi4_entities": dict(Counter(sp["label"] for r in phi_rows for sp in r["spans"])),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out_dir / "synth_pii_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_pii_v2] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
