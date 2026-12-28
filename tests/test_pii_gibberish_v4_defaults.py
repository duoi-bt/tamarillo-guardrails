"""Offline unit tests for PIISecretsGuard, GibberishGuard, and v4 default ONNX filenames (v0.5.4)."""
from __future__ import annotations

import inspect
import numpy as np
import pytest

from tamarillo_guardrails import (
    FactCheckGate,
    GIBBERISH_LABELS,
    GibberishGuard,
    GibberishResult,
    InjectionSpanGuard,
    PIISecretsGuard,
    ZeroShotPolicyGuard,
    decode_gibberish_logits,
    default_pii_onnx_filename,
    extract_pii_entities,
)


def test_v4_default_onnx_filenames_avoid_withheld_q8() -> None:
    inj_sig = inspect.signature(InjectionSpanGuard.__init__)
    assert inj_sig.parameters["onnx_filename"].default == "onnx/model.onnx"
    zs_sig = inspect.signature(ZeroShotPolicyGuard.__init__)
    assert zs_sig.parameters["onnx_filename"].default == "onnx/model.onnx"
    gib_sig = inspect.signature(GibberishGuard.__init__)
    assert gib_sig.parameters["onnx_filename"].default == "onnx/model.onnx"
    fc_sig = inspect.signature(FactCheckGate.__init__)
    assert fc_sig.parameters["onnx_filename"].default == "onnx/model.onnx"
    assert default_pii_onnx_filename("Tamarillo/pii-secrets-guard-tiny-en") == "onnx/model.onnx"
    assert default_pii_onnx_filename("Tamarillo/pii-secrets-guard-small") == "onnx/model_quantized.onnx"


def test_extract_pii_entities_and_redaction() -> None:
    text = "Email alice@acme.io with key sk-123456"
    # Tokens: "Email" (0,5), "alice" (6,11), "@acme.io" (11,19), "with" (20,24), "key" (25,28), "sk-123456" (29,38)
    offsets = [(0, 0), (0, 5), (6, 11), (11, 19), (20, 24), (25, 28), (29, 38), (0, 0)]
    id2label = {0: "O", 1: "B-EMAIL_ADDRESS", 2: "I-EMAIL_ADDRESS", 3: "B-API_KEY", 4: "I-API_KEY"}
    logits = np.full((len(offsets), 5), -5.0, dtype=np.float32)
    logits[0, 0] = 5.0
    logits[1, 0] = 5.0
    logits[2, 1] = 5.0
    logits[3, 2] = 5.0
    logits[4, 0] = 5.0
    logits[5, 0] = 5.0
    logits[6, 3] = 5.0
    logits[7, 0] = 5.0

    res = extract_pii_entities(text, offsets, logits, id2label, threshold=0.50)
    assert res.has_pii is True
    assert len(res.entities) == 2
    assert res.entities[0].entity_type == "EMAIL_ADDRESS"
    assert res.entities[0].text == "alice@acme.io"
    assert res.entities[1].entity_type == "API_KEY"
    assert res.entities[1].text == "sk-123456"
    assert res.redacted == "Email [REDACTED_EMAIL_ADDRESS] with key [REDACTED_API_KEY]"
    assert PIISecretsGuard.scan is PIISecretsGuard.redact


def test_decode_gibberish_logits() -> None:
    clean = decode_gibberish_logits([4.0, -2.0, -3.0, -3.0])
    assert isinstance(clean, GibberishResult)
    assert clean.label == "clean"
    assert clean.is_gibberish is False
    assert clean.gibberish_risk < 0.02

    noise = decode_gibberish_logits([-3.0, -1.0, 4.5, -2.0])
    assert noise.label == "noise"
    assert noise.is_gibberish is True
    assert noise.gibberish_risk > 0.99
    assert set(noise.probabilities.keys()) == set(GIBBERISH_LABELS)
    assert GibberishGuard.scan is GibberishGuard.classify

    with pytest.raises(ValueError):
        decode_gibberish_logits([1.0, 2.0])
