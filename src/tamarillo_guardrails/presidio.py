"""
Drop-in Microsoft Presidio Recognizer for Tamarillo/pii-secrets-guard-{tiny-en,small,base}.

Advantages over legacy Presidio NER defaults:
  - Apache-2.0 license (100% commercially clean; zero ai4privacy / CC-BY-NC-ND taint)
  - Native 8,192-token context (single-pass redaction on long logs, transcripts, and agent tool outputs)
  - Detects 21 canonical PII, PHI, AND developer/agent secrets (API_KEY, AUTH_TOKEN, DATABASE_URI, PRIVATE_KEY, PASSWORD)
  - Supports both PyTorch (`transformers`) and CPU ONNX (`onnxruntime`)

Usage:
    from presidio_analyzer import AnalyzerEngine
    from presidio_tamarillo import TamarilloPiiSecretsRecognizer

    analyzer = AnalyzerEngine()
    analyzer.registry.add_recognizer(
        TamarilloPiiSecretsRecognizer(model_id="Tamarillo/pii-secrets-guard-tiny-en")
    )
    results = analyzer.analyze(
        text="Contact Elena at elena@acme.io with key sk-proj-AbCdEf1234567890",
        language="en",
    )
"""
from __future__ import annotations

from typing import List, Optional

from presidio_analyzer import EntityRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

TAMARILLO_TO_PRESIDIO = {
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


class TamarilloPiiSecretsRecognizer(EntityRecognizer):
    """Presidio EntityRecognizer backed by Tamarillo/pii-secrets-guard (Apache-2.0, 8K context)."""

    def __init__(
        self,
        model_id: str = "Tamarillo/pii-secrets-guard-tiny-en",
        supported_language: str = "en",
        min_score: float = 0.50,
        device: int = -1,
        entity_mapping: Optional[dict[str, str]] = None,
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
            out.append(
                RecognizerResult(
                    entity_type=mapped,
                    start=int(item["start"]),
                    end=int(item["end"]),
                    score=score,
                )
            )
        return out
