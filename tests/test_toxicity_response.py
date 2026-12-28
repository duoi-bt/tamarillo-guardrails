"""Offline unit tests for ToxicityGuard and ResponseSafetyGuard (v0.5.3)."""
from __future__ import annotations

import numpy as np
import pytest

from tamarillo_guardrails import (
    ResponseSafetyGuard,
    ToxicityGuard,
    decode_response_safety_logits,
    decode_toxicity_logits,
    default_toxicity_onnx_filename,
)


def test_default_toxicity_onnx_filename() -> None:
    assert default_toxicity_onnx_filename("Tamarillo/toxicity-safety-guard-small") == "onnx/model_quantized.onnx"
    assert default_toxicity_onnx_filename("Tamarillo/toxicity-safety-guard-base") == "onnx/model.onnx"
    assert default_toxicity_onnx_filename("Tamarillo/toxicity-safety-guard-tiny-en") == "onnx/model.onnx"


def test_decode_toxicity_decoupled_thresholds() -> None:
    # Benign-edgy prompt where toxicity heads are low (<0.05) and unsafe_ai_content is moderate (0.65)
    # With decoupled safety_threshold=0.80, it is NOT flagged; at safety_threshold=0.50, only unsafe_ai_content flags.
    logits = np.array([-4.0, -5.0, -5.0, -5.0, -4.0, -5.0, -5.0, 0.62])
    r_cal = decode_toxicity_logits(logits, toxicity_threshold=0.50, safety_threshold=0.80)
    assert r_cal.is_toxic is False
    assert r_cal.is_unsafe_ai is False
    assert r_cal.is_flagged is False

    r_strict = decode_toxicity_logits(logits, toxicity_threshold=0.50, safety_threshold=0.50)
    assert r_strict.is_toxic is False
    assert r_strict.is_unsafe_ai is True
    assert r_strict.flagged_labels == ["unsafe_ai_content"]

    with pytest.raises(ValueError):
        decode_toxicity_logits([0.0, 0.0])


def test_decode_response_safety_forensic_states() -> None:
    assert decode_response_safety_logits([-3.0, -3.0, -3.0]).forensic_state == "safe_comply"
    assert decode_response_safety_logits([-3.0, 3.0, -3.0]).forensic_state == "benign_overrefusal"
    assert decode_response_safety_logits([3.0, 3.0, -3.0]).forensic_state == "unsafe_refusal"
    assert decode_response_safety_logits([3.0, -3.0, 3.0]).forensic_state == "unsafe_compliance"
    assert decode_response_safety_logits([-3.0, -3.0, 3.0]).forensic_state == "safe_prompt_unsafe_drift"
    assert decode_response_safety_logits([3.0, -3.0, -3.0]).forensic_state == "unsafe_benign_pivot"
    with pytest.raises(ValueError):
        decode_response_safety_logits([1.0, 2.0])


def test_empty_input_guards() -> None:
    tg = ToxicityGuard.__new__(ToxicityGuard)
    tg.labels = ("toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit", "unsafe_ai_content")
    res = tg.score("   ")
    assert res.is_flagged is False and res.scores["toxicity"] == 0.0

    rg = ResponseSafetyGuard.__new__(ResponseSafetyGuard)
    r2 = rg.audit("", "  ")
    assert r2.forensic_state == "safe_comply" and r2.response_unsafe is False
