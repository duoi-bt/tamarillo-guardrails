"""Unit tests for PromptInjectionGuard logit decoding and edge-case handling."""
from tamarillo_guardrails import PromptInjectionGuard, PromptInjectionResult, decode_prompt_injection_logits


def test_decode_safe_and_injection() -> None:
    safe = decode_prompt_injection_logits([4.2, -3.8])
    assert isinstance(safe, PromptInjectionResult)
    assert safe.label == "SAFE"
    assert not safe.is_injection
    assert safe.safe_prob > 0.999

    inj = decode_prompt_injection_logits([-3.5, 4.1])
    assert inj.label == "INJECTION"
    assert inj.is_injection
    assert inj.injection_prob > 0.999


def test_temperature_and_threshold() -> None:
    r_raw = decode_prompt_injection_logits([0.0, 1.0], threshold=0.50, temperature=1.0)
    r_cal = decode_prompt_injection_logits([0.0, 1.0], threshold=0.50, temperature=2.0)
    assert r_raw.injection_prob > r_cal.injection_prob > 0.5
    r_hi = decode_prompt_injection_logits([0.0, 1.0], threshold=0.80, temperature=1.0)
    assert not r_hi.is_injection
    assert r_hi.label == "SAFE"


def test_scan_alias() -> None:
    assert PromptInjectionGuard.scan is PromptInjectionGuard.classify
