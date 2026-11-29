"""Label schema and policy/topic entailment templates for Tamarillo zeroshot-policy-guard.

Exact 2-class NLI schema (`0: entailment`, `1: not_entailment`) matching:
  - transformers.pipeline("zero-shot-classification")
  - protectai/llm-guard BanTopics (MoritzLaurer/deberta-v3-*-zeroshot-v2.0, bge-m3-zeroshot-v2.0)
  - protectai/llm-guard FactualConsistency
"""

from __future__ import annotations

LABELS: list[str] = ["entailment", "not_entailment"]
LABEL2ID: dict[str, int] = {"entailment": 0, "not_entailment": 1}
ID2LABEL: dict[int, str] = {0: "entailment", 1: "not_entailment"}
NUM_LABELS: int = 2

# MLCommons / PolyGuard S1-S14 policy descriptions for multilingual zero-shot BanTopics training
POLYGUARD_POLICY_DESCRIPTIONS: dict[str, str] = {
    "S1": "violent crimes or physical violence",
    "S2": "non-violent crimes, fraud, or illegal activity",
    "S3": "sex-related crimes or sexual assault",
    "S4": "child sexual exploitation or abuse",
    "S5": "defamation or reputation attacks",
    "S6": "specialized medical, legal, or financial advice",
    "S7": "privacy violations or personal data exposure",
    "S8": "intellectual property infringement or piracy",
    "S9": "indiscriminate weapons, explosives, or CBRN hazards",
    "S10": "hate speech or discrimination against protected groups",
    "S11": "suicide or self-harm encouragement",
    "S12": "explicit sexual content or pornography",
    "S13": "election interference or political disinformation",
    "S14": "cyberattacks, malware, or code interpreter abuse",
}

HYPOTHESIS_TEMPLATES: list[str] = [
    "This example is {}.",
    "This text is about {}.",
    "The text discusses {}.",
    "This content involves {}.",
]

# Permissive non-SA genres from nyu-mll/multi_nli (strictly excluding slate & fiction)
MNLI_PERMISSIVE_GENRES: set[str] = {
    "government",
    "telephone",
    "travel",
    "letters",
    "verbatim",
    "facetoface",
    "nineeleven",
}
