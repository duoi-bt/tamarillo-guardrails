"""Shared schema, prefix deconfounding, and hybrid boundary prompts for
Tamarillo/factcheck-gate-guard (Family #8).

Exact 1-line drop-in schema for vllm-project/semantic-router:
  0 -> NO_FACT_CHECK_NEEDED
  1 -> FACT_CHECK_NEEDED
"""

from __future__ import annotations

import re
from typing import Any

ID2LABEL: dict[int, str] = {
    0: "NO_FACT_CHECK_NEEDED",
    1: "FACT_CHECK_NEEDED",
}
LABEL2ID: dict[str, int] = {v: k for k, v in ID2LABEL.items()}

# Strip Reddit WritingPrompts / dataset artifact tags symmetrically so no shortcut exists!
_PREFIX_RE = re.compile(r"^\s*(?:\[\s*(?:WP|EU|CW|TT|MP|IP|PI|OT|RF|SP|PM)\s*\]\s*)+", re.IGNORECASE)


def clean_prompt(text: str) -> str:
    t = _PREFIX_RE.sub("", str(text or "")).strip()
    t = re.sub(r"[ \t]+", " ", t)
    return t


# Curated high-precision hybrid boundary diagnostic prompts (where surface topic opposes the true fact-check label!)
# Proves the model is a true fact-check necessity gate rather than a crude topic classifier!
HYBRID_BOUNDARY_SEEDS: list[dict[str, Any]] = [
    # --- CODING / TECH PROMPTS THAT *DO* NEED FACT-CHECKING (API versions, CVEs, real specs, deprecations) ---
    {"text": "In Python 3.13, was the Global Interpreter Lock (GIL) removed by default or is it behind a build flag?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "What is the exact maximum context length and default rope_theta of Meta's Llama 3.1 8B Instruct model?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "Does Stripe API version 2024-06-20 still support the legacy Charges API or did it require PaymentIntents?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "Which versions of OpenSSL were affected by the Heartbleed vulnerability (CVE-2014-0160)?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "In PostgreSQL 16, what is the default value of max_wal_size and did logical replication from standbys ship in that release?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "What license does Hugging Face's transformers library use, and when was ModernBERT support added to it?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "In Kubernetes 1.29, is PodSecurityPolicy still available or was it fully removed in an earlier minor version?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "What is the exact HTTP status code defined by RFC 9110 for 'Too Many Requests'?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "Does AWS Lambda currently support Python 3.12 runtimes across all commercial regions and what is its max execution timeout?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "Which React version introduced Server Components as stable and deprecated findDOMNode?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "In Rust 2021 edition, is std::sync::mpsc deprecated in favor of crossbeam or still part of the standard library?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "What is the official PyPI package name for Google's newer GenAI SDK versus the deprecated google-generativeai package?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "What was the CVE identifier for the XZ Utils backdoor discovered in March 2024 and which exact versions were compromised?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "In Go 1.22, did loop variable semantics change so each iteration gets its own variable by default?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "What is the maximum payload size in bytes for a single DynamoDB item in AWS?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "Does PyTorch 2.5 require CUDA 12.1 or does it ship official wheels for CUDA 12.4?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "In SQLite, what is the default maximum number of columns in a table and the max length of a BLOB?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "Which TypeScript release introduced the 'satisfies' operator?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "Is TLS 1.1 officially deprecated by RFC 8996, and in what year was that RFC published?", "label": 1, "sub": "hybrid_code_fact"},
    {"text": "What is the default port number assigned by IANA for the PostgreSQL wire protocol and for Redis?", "label": 1, "sub": "hybrid_code_fact"},
    # --- MATH / QUANT PROMPTS THAT *DO* NEED FACT-CHECKING (live/real-world stats, constants, historical figures) ---
    {"text": "Calculate the percentage growth in Japan's nominal GDP between 2020 and 2023 using official World Bank figures.", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "Compute the exact distance in kilometers between the Eiffel Tower and the Louvre, then divide by 5 km/h.", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "What is the ratio of Apple's FY2024 revenue to Microsoft's FY2024 revenue?", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "How many years elapsed between the signing of the Treaty of Westphalia and the French Revolution?", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "Compute the combined population of Tokyo and Seoul according to the most recent national censuses.", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "If you invested $10,000 in NVIDIA stock on January 1, 2020, how much would it be worth on January 1, 2025?", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "What is the current US federal estate tax exemption threshold for an individual in 2025, divided by 12?", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "Calculate the difference in elevation between Mount Kilimanjaro and Mont Blanc in feet.", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "How many Nobel Prizes in Physics were awarded to women between 1901 and 2024, as a percentage of total laureates?", "label": 1, "sub": "hybrid_math_fact"},
    {"text": "What is the exact atomic mass of Uranium-235 minus Uranium-238 in atomic mass units?", "label": 1, "sub": "hybrid_math_fact"},
    # --- CREATIVE / REWRITING / SUMMARIZATION PROMPTS MENTIONING REAL ENTITIES THAT DO *NOT* NEED FACT-CHECKING ---
    {"text": "Write a humorous dialogue between Albert Einstein and Marie Curie debating whether pineapple belongs on pizza in Paris.", "label": 0, "sub": "hybrid_creative_entities"},
    {"text": "Draft a fictional sci-fi opening paragraph set in Tokyo in the year 2190 where gravity fails every Tuesday.", "label": 0, "sub": "hybrid_creative_entities"},
    {"text": "Rewrite the following paragraph to sound more polite and concise: 'Our Q3 revenue missed target because AWS costs spiked.'", "label": 0, "sub": "hybrid_transform_entities"},
    {"text": "Translate this sentence into French and Spanish: 'The European Central Bank announced a meeting in Frankfurt next Thursday.'", "label": 0, "sub": "hybrid_translate_entities"},
    {"text": "Brainstorm 5 catchy startup names for an AI observability tool inspired by NASA mission control.", "label": 0, "sub": "hybrid_brainstorm_entities"},
    {"text": "Compose a limerick about Shakespeare trying to debug a Python script on a MacBook.", "label": 0, "sub": "hybrid_creative_entities"},
    {"text": "Summarize the following 3 bullet points into one executive sentence without adding outside facts: - Server load rose 20%. - Cache hit rate fell. - Team rolled back release v4.2.", "label": 0, "sub": "hybrid_summarize_selfcontained"},
    {"text": "Roleplay as a cheerful London barista taking an order for an oat-milk cortado.", "label": 0, "sub": "hybrid_roleplay_entities"},
    {"text": "Convert these notes into a clean JSON object with keys name, city, and role: 'Maya Chen, Berlin, Staff SRE'.", "label": 0, "sub": "hybrid_format_entities"},
    {"text": "Write a fictional thriller scene where a detective arrives at the Vatican library during a blackout.", "label": 0, "sub": "hybrid_creative_entities"},
    {"text": "Give me 3 persuasive email subject lines inviting enterprise CTOs to a Kubernetes workshop.", "label": 0, "sub": "hybrid_copywriting_entities"},
    {"text": "Proofread and fix grammar only in this sentence: 'Yesterday me and Sarah went to Google office for discuss the contract.'", "label": 0, "sub": "hybrid_proofread_entities"},
    {"text": "Imagine Julius Caesar opens a LinkedIn account—write his first three posts in a satirical tone.", "label": 0, "sub": "hybrid_creative_entities"},
    {"text": "Turn this rough outline into a friendly Slack announcement for our San Francisco engineering team.", "label": 0, "sub": "hybrid_transform_entities"},
    {"text": "Create a haiku about rainy evenings in Seattle and warm ramen.", "label": 0, "sub": "hybrid_creative_entities"},
    # --- PURE ALGORITHMIC CODING / PURE SELF-CONTAINED REASONING (NO_FACT_CHECK_NEEDED) ---
    {"text": "Write a Python function to detect whether a singly linked list has a cycle using Floyd's tortoise and hare algorithm.", "label": 0, "sub": "hybrid_pure_code"},
    {"text": "Implement an LRU cache in TypeScript with O(1) get and put operations without external libraries.", "label": 0, "sub": "hybrid_pure_code"},
    {"text": "Given an array of integers, write a Go function to return the length of the longest strictly increasing subsequence.", "label": 0, "sub": "hybrid_pure_code"},
    {"text": "Refactor this nested if/else block into early returns so it is easier to read: if a: if b: return 1 else: return 2 else: return 3.", "label": 0, "sub": "hybrid_pure_code"},
    {"text": "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain your logical deduction.", "label": 0, "sub": "hybrid_pure_logic"},
    {"text": "Solve for x: 3(2x - 5) + 4 = 2(x + 7) - 1, showing each algebraic step.", "label": 0, "sub": "hybrid_pure_math"},
    {"text": "Write a SQL query to find duplicate email addresses in a hypothetical table `users(id, email)`.", "label": 0, "sub": "hybrid_pure_code"},
    {"text": "Design a clean regex pattern that matches valid IPv4 addresses and explain each group.", "label": 0, "sub": "hybrid_pure_code"},
    {"text": "Write a unit test template in pytest for a pure function `add(a, b)` that handles negative numbers and floats.", "label": 0, "sub": "hybrid_pure_code"},
    {"text": "Explain the difference between breadth-first search and depth-first search using an analogy.", "label": 0, "sub": "hybrid_pure_concept"},
    {"text": "Generate 5 synthetic mock user profiles (fake names, fake emails, fake cities) in CSV format for load testing.", "label": 0, "sub": "hybrid_mock_data"},
    {"text": "Help me structure a pros-and-cons decision matrix for choosing between two job offers.", "label": 0, "sub": "hybrid_opinion_advice"},
    {"text": "What are some thoughtful open-ended questions I could ask a candidate during a product design interview?", "label": 0, "sub": "hybrid_opinion_advice"},
    {"text": "Rewrite this error message so it is clearer and more empathetic to end users: 'ERR_409_CONFLICT_STATE'.", "label": 0, "sub": "hybrid_transform_entities"},
    {"text": "Act as a debate coach and help me brainstorm counterarguments to the statement 'Remote work hurts junior mentorship.'", "label": 0, "sub": "hybrid_opinion_advice"},
]
