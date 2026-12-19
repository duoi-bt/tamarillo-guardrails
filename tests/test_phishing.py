"""Unit tests for tamarillo_guardrails.phishing (stdlib-only, no network required)."""

from __future__ import annotations

import unittest

from tamarillo_guardrails.phishing import (
    PhishingGuard,
    PhishingResult,
    _default_onnx_filename,
    decode_phishing_logits,
)


class TestPhishingAdapter(unittest.TestCase):
    def test_decode_phishing_positive_and_negative(self) -> None:
        r_pos = decode_phishing_logits([-2.0, 3.0], threshold=0.50)
        self.assertIsInstance(r_pos, PhishingResult)
        self.assertTrue(r_pos.is_phishing)
        self.assertEqual(r_pos.label, "phishing")
        self.assertGreater(r_pos.phishing_prob, 0.99)
        self.assertAlmostEqual(r_pos.phishing_prob + r_pos.benign_prob, 1.0, places=4)

        r_neg = decode_phishing_logits([2.5, -2.5], threshold=0.50)
        self.assertFalse(r_neg.is_phishing)
        self.assertEqual(r_neg.label, "benign")
        self.assertLess(r_neg.phishing_prob, 0.01)

    def test_temperature_scaling_softens_confidence(self) -> None:
        raw = decode_phishing_logits([0.0, 2.0], temperature=1.0)
        cal = decode_phishing_logits([0.0, 2.0], temperature=1.5)
        self.assertGreater(raw.phishing_prob, cal.phishing_prob)
        self.assertGreater(cal.phishing_prob, 0.5)

    def test_resolve_calibration_modalities(self) -> None:
        g = PhishingGuard.__new__(PhishingGuard)
        g.calibration = {
            "temperature": 1.4914,
            "by_modality": {
                "overall": {"val_opt_thr": 0.71},
                "email": {"val_opt_thr": 0.19},
                "url": {"val_opt_thr": 0.71},
                "agent_tool_output": {"val_opt_thr": 0.18},
            },
        }
        t_em, thr_em = g._resolve_cal("email", None)
        self.assertAlmostEqual(t_em, 1.4914, places=4)
        self.assertAlmostEqual(thr_em, 0.19, places=4)

        _, thr_url = g._resolve_cal("url", None)
        self.assertAlmostEqual(thr_url, 0.71, places=4)

        _, thr_override = g._resolve_cal("url", 0.42)
        self.assertAlmostEqual(thr_override, 0.42, places=4)

    def test_empty_text_returns_benign(self) -> None:
        g = PhishingGuard.__new__(PhishingGuard)
        g.calibration = None
        res = g.classify("   ")
        self.assertEqual(res.label, "benign")
        self.assertFalse(res.is_phishing)
        self.assertEqual(res.phishing_prob, 0.0)

    def test_default_onnx_filename_per_size(self) -> None:
        self.assertEqual(_default_onnx_filename("Tamarillo/phishing-guard-tiny-en"), "onnx/model_quantized.onnx")
        self.assertEqual(_default_onnx_filename("Tamarillo/phishing-guard-small"), "onnx/model_quantized.onnx")
        self.assertEqual(_default_onnx_filename("Tamarillo/phishing-guard-base"), "onnx/model_quantized.onnx")


if __name__ == "__main__":
    unittest.main()
