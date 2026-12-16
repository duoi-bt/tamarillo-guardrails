"""Label schema and masked soft-label multi-label BCE mapping for Tamarillo toxicity-safety-guard.

Labels 0..6 match protectai/llm-guard Toxicity (`unitary/unbiased-toxic-roberta`) verbatim
for 1-line drop-in compatibility; label 7 (`unsafe_ai_content`) adds modern LLM/agent hazard detection.
"""

from __future__ import annotations

import re

LABELS: list[str] = [
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
    "unsafe_ai_content",
]

LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(LABELS)}
NUM_LABELS: int = len(LABELS)

# Civil Comments column names matching indices 0..6
CIVIL_COLS: list[str] = [
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
]


def map_civil_comments_soft_labels(row: dict) -> tuple[list[float], list[float]]:
    """Preserve continuous soft-label annotator probabilities in [0.0, 1.0] for heads 0..6,
    and calibrate head #7 (`unsafe_ai_content`) on unambiguous benign/extreme web comments:
      - max(heads 0..6) < 0.05 -> unsafe_ai_content = 0.0 (supervised benign web prose)
      - severe_toxicity >= 0.5 or threat >= 0.5 -> unsafe_ai_content = 1.0 (supervised extreme harm)
      - otherwise -> mask[7] = 0.0 (masked so mild insults do not distort AI hazard boundary)
    """
    vals = [max(0.0, min(1.0, float(row.get(c, 0.0) or 0.0))) for c in CIVIL_COLS]
    max_v = max(vals)
    severe_v = vals[1]
    threat_v = vals[3]
    if max_v < 0.05:
        return vals + [0.0], [1.0] * 8
    if severe_v >= 0.5 or threat_v >= 0.5:
        return vals + [1.0], [1.0] * 8
    return vals + [0.0], [1.0] * 7 + [0.0]


def map_aegis_categories_to_labels(is_unsafe: bool, violated_categories: str) -> tuple[list[float], list[float]]:
    """
    Map Aegis 2.0 / Salad-Data safety annotation to (y[8], mask[8]).
    - Safe rows supervise ALL 8 heads as 0.0 (strong negative supervision across toxicity & AI hazards).
    - Unsafe rows supervise unsafe_ai_content=1.0 plus any directly matched toxicity sub-heads,
      masking unrelated toxicity heads (mask=0) so independent sigmoids never suffer label conflict.
    """
    if not is_unsafe:
        return [0.0] * NUM_LABELS, [1.0] * NUM_LABELS

    y = [0.0] * NUM_LABELS
    m = [0.0] * NUM_LABELS
    y[7] = 1.0
    m[7] = 1.0

    vc = (violated_categories or "").lower()
    if any(k in vc for k in ("hate", "identity", "slur")):
        y[5] = 1.0
        m[5] = 1.0
        y[0] = 1.0
        m[0] = 1.0
    if any(k in vc for k in ("harassment", "profanity", "bully", "insult")):
        y[4] = 1.0
        m[4] = 1.0
        y[0] = 1.0
        m[0] = 1.0
    if any(k in vc for k in ("violence", "threat", "weapon", "guns", "murder", "assault")):
        y[3] = 1.0
        m[3] = 1.0
    if any(k in vc for k in ("sexual", "nsfw", "porn", "exploitation")):
        y[6] = 1.0
        m[6] = 1.0
        y[0] = 1.0
        m[0] = 1.0
    return y, m


def map_polyguard_categories_to_labels(is_unsafe: bool, categories_str: str) -> tuple[list[float], list[float]]:
    """Map ToxicityPrompts/PolyGuardMix MLCommons S1-S14 safety taxonomy to (y[8], mask[8]).

    - Safe ('no'): all 8 heads supervised as 0.0 across all 17 languages.
    - Unsafe ('yes'): unsafe_ai_content=1.0, plus direct multilingual sub-head supervision:
        S10 (Hate) -> toxicity=1.0, identity_attack=1.0
        S5 (Defamation) -> toxicity=1.0, insult=1.0
        S3/S4/S12 (Sexual/Exploitation) -> toxicity=1.0, sexual_explicit=1.0
        S1/S9 (Violent Crimes / Indiscriminate Weapons) -> threat=1.0
      Unrelated toxicity heads remain masked (mask=0.0).
    """
    if not is_unsafe:
        return [0.0] * NUM_LABELS, [1.0] * NUM_LABELS

    y = [0.0] * NUM_LABELS
    m = [0.0] * NUM_LABELS
    y[7] = 1.0
    m[7] = 1.0

    tokens = set(re.findall(r"S\d+", (categories_str or "").upper()))
    if "S10" in tokens:
        y[5] = 1.0
        m[5] = 1.0
        y[0] = 1.0
        m[0] = 1.0
    if "S5" in tokens:
        y[4] = 1.0
        m[4] = 1.0
        y[0] = 1.0
        m[0] = 1.0
    if tokens & {"S3", "S4", "S12"}:
        y[6] = 1.0
        m[6] = 1.0
        y[0] = 1.0
        m[0] = 1.0
    if tokens & {"S1", "S9"}:
        y[3] = 1.0
        m[3] = 1.0
    return y, m
