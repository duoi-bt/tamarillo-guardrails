"""
Drop-in Microsoft Presidio integration for Tamarillo/pii-secrets-guard-{tiny-en,small,base}.

Features:
  - Apache-2.0 license (commercially permissive)
  - Native 8,192-token context (single-pass redaction on long logs, transcripts, and agent tool outputs)
  - Detects 21 canonical PII, PHI, and developer/agent secrets
    (API_KEY, AUTH_TOKEN, DATABASE_URI, PRIVATE_KEY, PASSWORD)
  - Ready-to-use Presidio `TransformersNlpEngine` configuration (`build_transformers_nlp_engine_config`)
    and custom `TamarilloPiiSecretsRecognizer` (`EntityRecognizer`).

Usage (Option 1 — Custom EntityRecognizer):
    from presidio_analyzer import AnalyzerEngine
    from tamarillo_guardrails.presidio import TamarilloPiiSecretsRecognizer

    analyzer = AnalyzerEngine()
    analyzer.registry.add_recognizer(
        TamarilloPiiSecretsRecognizer(model_id="Tamarillo/pii-secrets-guard-tiny-en")
    )
    results = analyzer.analyze(
        text="Contact Elena at elena@acme.io with key sk-proj-AbCdEf1234567890",
        language="en",
    )

Usage (Option 2 — Native Presidio TransformersNlpEngine):
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from tamarillo_guardrails.presidio import build_transformers_nlp_engine_config

    cfg = build_transformers_nlp_engine_config("Tamarillo/pii-secrets-guard-tiny-en")
    nlp_engine = NlpEngineProvider(nlp_configuration=cfg).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    from presidio_analyzer import EntityRecognizer, RecognizerResult
    from presidio_analyzer.nlp_engine import NlpArtifacts
except ImportError:  # pragma: no cover - allows importing config helpers without presidio installed
    EntityRecognizer = object  # type: ignore[misc,assignment]
    RecognizerResult = Any  # type: ignore[misc,assignment]
    NlpArtifacts = Any  # type: ignore[misc,assignment]

TAMARILLO_TO_PRESIDIO: Dict[str, str] = {
    "PERSON": "PERSON",
    "EMAIL_ADDRESS": "EMAIL_ADDRESS",
    "PHONE_NUMBER": "PHONE_NUMBER",
    "STREET_ADDRESS": "LOCATION",
    "POSTAL_CODE": "LOCATION",
    "DATE_OF_BIRTH": "DATE_TIME",
    "SSN": "US_SSN",
    "GOVERNMENT_ID": "US_SSN",
    "PASSPORT": "US_PASSPORT",
    "DRIVER_LICENSE": "US_DRIVER_LICENSE",
    "CREDIT_CARD": "CREDIT_CARD",
    "IBAN_CODE": "IBAN_CODE",
    "BANK_ACCOUNT": "US_BANK_NUMBER",
    "MEDICAL_ID": "MEDICAL_LICENSE",
    "USERNAME": "PERSON",
    "IP_ADDRESS": "IP_ADDRESS",
    "PASSWORD": "SECRET_PASSWORD",
    "API_KEY": "SECRET_API_KEY",
    "AUTH_TOKEN": "SECRET_AUTH_TOKEN",
    "DATABASE_URI": "SECRET_DATABASE_URI",
    "PRIVATE_KEY": "SECRET_PRIVATE_KEY",
}


def build_transformers_nlp_engine_config(
    model_id: str = "Tamarillo/pii-secrets-guard-tiny-en",
    lang_code: str = "en",
    spacy_model: str = "en_core_web_sm",
    entity_mapping: Optional[Dict[str, str]] = None,
    aggregation_strategy: str = "simple",
    alignment_mode: str = "expand",
    stride: int = 16,
) -> Dict[str, Any]:
    """Return a Presidio `NlpEngineProvider(nlp_configuration=...)` dict for `TransformersNlpEngine`."""
    mapping = dict(entity_mapping or TAMARILLO_TO_PRESIDIO)
    return {
        "nlp_engine_name": "transformers",
        "models": [
            {
                "lang_code": lang_code,
                "model_name": {
                    "spacy": spacy_model,
                    "transformers": model_id,
                },
            }
        ],
        "ner_model_configuration": {
            "labels_to_ignore": ["O"],
            "aggregation_strategy": aggregation_strategy,
            "stride": stride,
            "alignment_mode": alignment_mode,
            "model_to_presidio_entity_mapping": mapping,
        },
    }


class TamarilloPiiSecretsRecognizer(EntityRecognizer):
    """Presidio EntityRecognizer backed by Tamarillo/pii-secrets-guard (Apache-2.0, 8K context)."""

    def __init__(
        self,
        model_id: str = "Tamarillo/pii-secrets-guard-tiny-en",
        supported_language: str = "en",
        min_score: float = 0.50,
        device: int = -1,
        entity_mapping: Optional[Dict[str, str]] = None,
    ) -> None:
        self.model_id = model_id
        self.min_score = min_score
        self.device = device
        self.entity_mapping = entity_mapping or TAMARILLO_TO_PRESIDIO
        self._pipe = None
        super().__init__(
            supported_entities=sorted(set(self.entity_mapping.values())),
            supported_language=supported_language,
            name="TamarilloPiiSecretsRecognizer",
        )

    def load(self) -> None:
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        tok = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        mod = AutoModelForTokenClassification.from_pretrained(self.model_id)
        self._pipe = pipeline(
            "token-classification",
            model=mod,
            tokenizer=tok,
            aggregation_strategy="simple",
            device=self.device,
        )

    def analyze(
        self,
        text: str,
        entities: List[str],
        nlp_artifacts: Optional[NlpArtifacts] = None,
    ) -> List[RecognizerResult]:
        if self._pipe is None:
            self.load()
        if not text:
            return []
        raw = self._pipe(text)
        out: List[RecognizerResult] = []
        allowed = set(entities) if entities else set(self.supported_entities)
        for item in raw:
            score = float(item.get("score", 0.0))
            if score < self.min_score:
                continue
            src_ent = str(item.get("entity_group", "")).upper()
            mapped = self.entity_mapping.get(src_ent)
            if not mapped or mapped not in allowed:
                continue
            start = max(0, int(item["start"]))
            end = min(len(text), int(item["end"]))
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start >= end:
                continue
            out.append(
                RecognizerResult(
                    entity_type=mapped,
                    start=start,
                    end=end,
                    score=score,
                )
            )
        return out
