from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import types

import pytest

# Provide lightweight stub for presidio_analyzer when testing offline without spaCy/Presidio installed
if "presidio_analyzer" not in sys.modules:
    pa = types.ModuleType("presidio_analyzer")
    pa_nlp = types.ModuleType("presidio_analyzer.nlp_engine")

    @dataclass
    class _RecognizerResult:
        entity_type: str
        start: int
        end: int
        score: float

    class _EntityRecognizer:
        def __init__(self, supported_entities, supported_language="en", name=None):
            self.supported_entities = supported_entities
            self.supported_language = supported_language
            self.name = name

    pa.EntityRecognizer = _EntityRecognizer
    pa.RecognizerResult = _RecognizerResult
    pa_nlp.NlpArtifacts = object
    sys.modules["presidio_analyzer"] = pa
    sys.modules["presidio_analyzer.nlp_engine"] = pa_nlp

from tamarillo_guardrails.presidio import (
    TAMARILLO_TO_PRESIDIO,
    TamarilloPiiSecretsRecognizer,
    build_transformers_nlp_engine_config,
)


def test_presidio_entity_mapping_covers_21_classes():
    assert len(TAMARILLO_TO_PRESIDIO) == 21
    for secret_key in ("PASSWORD", "API_KEY", "AUTH_TOKEN", "DATABASE_URI", "PRIVATE_KEY"):
        assert TAMARILLO_TO_PRESIDIO[secret_key].startswith("SECRET_")
    assert TAMARILLO_TO_PRESIDIO["EMAIL_ADDRESS"] == "EMAIL_ADDRESS"
    assert TAMARILLO_TO_PRESIDIO["SSN"] == "US_SSN"


def test_build_transformers_nlp_engine_config_matches_yaml():
    cfg = build_transformers_nlp_engine_config("Tamarillo/pii-secrets-guard-tiny-en")
    assert cfg["nlp_engine_name"] == "transformers"
    assert cfg["models"][0]["lang_code"] == "en"
    assert cfg["models"][0]["model_name"]["transformers"] == "Tamarillo/pii-secrets-guard-tiny-en"
    ner = cfg["ner_model_configuration"]
    assert ner["labels_to_ignore"] == ["O"]
    assert ner["model_to_presidio_entity_mapping"] == TAMARILLO_TO_PRESIDIO

    yaml_path = Path(__file__).resolve().parents[1] / "integrations" / "presidio" / "presidio_tamarillo_config.yaml"
    yaml_txt = yaml_path.read_text(encoding="utf-8")
    for src_k, dst_v in TAMARILLO_TO_PRESIDIO.items():
        assert f"{src_k}: {dst_v}" in yaml_txt


def test_recognizer_filters_by_score_and_entities():
    rec = TamarilloPiiSecretsRecognizer(min_score=0.60)
    rec._pipe = lambda text: [
        {"entity_group": "EMAIL_ADDRESS", "start": 10, "end": 25, "score": 0.95},
        {"entity_group": "API_KEY", "start": 30, "end": 50, "score": 0.88},
        {"entity_group": "PERSON", "start": 0, "end": 5, "score": 0.42},  # below min_score
    ]
    assert rec.analyze("", entities=["EMAIL_ADDRESS"]) == []

    all_hits = rec.analyze("x" * 60, entities=[])
    assert [(r.entity_type, r.start, r.end) for r in all_hits] == [
        ("EMAIL_ADDRESS", 10, 25),
        ("SECRET_API_KEY", 30, 50),
    ]

    only_secrets = rec.analyze("x" * 60, entities=["SECRET_API_KEY"])
    assert len(only_secrets) == 1
    assert only_secrets[0].entity_type == "SECRET_API_KEY"


def test_recognizer_trims_bpe_leading_whitespace():
    text = "Contact Elena Vargas at elena@acme.io"
    rec = TamarilloPiiSecretsRecognizer(min_score=0.50)
    rec._pipe = lambda _t: [
        {"entity_group": "PERSON", "start": 7, "end": 20, "score": 0.97},
        {"entity_group": "EMAIL_ADDRESS", "start": 23, "end": 37, "score": 0.98},
    ]
    hits = rec.analyze(text, entities=[])
    assert [(h.entity_type, text[h.start:h.end]) for h in hits] == [
        ("PERSON", "Elena Vargas"),
        ("EMAIL_ADDRESS", "elena@acme.io"),
    ]
