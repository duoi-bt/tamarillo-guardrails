"""Unit tests for tamarillo_guardrails adapters (offline, zero network required)."""
from __future__ import annotations

import unittest
import numpy as np

from tamarillo_guardrails.groundedness import merge_hallucinated_spans, topk_lme_score


class TestGroundednessMath(unittest.TestCase):
    def test_topk_lme_empty(self) -> None:
        cons, peak = topk_lme_score(np.array([], dtype=np.float32))
        self.assertEqual(cons, 1.0)
        self.assertEqual(peak, 0.0)

    def test_topk_lme_monotonic(self) -> None:
        cons_clean, peak_clean = topk_lme_score(np.array([-5.0, -4.5, -6.0], dtype=np.float32))
        cons_hal, peak_hal = topk_lme_score(np.array([-5.0, 4.5, 4.2, -3.0], dtype=np.float32))
        self.assertGreater(cons_clean, 0.98)
        self.assertLess(peak_clean, 0.02)
        self.assertLess(cons_hal, 0.15)
        self.assertGreater(peak_hal, 0.98)

    def test_merge_hallucinated_spans(self) -> None:
        resp = "Q3 revenue reached $4.8 million and covers flood damage."
        # Tokens covering "$4.8" (19..23), "million" (24..31), "covers" (36..42), "flood" (43..48)
        offsets = [[0, 2], [19, 23], [24, 31], [32, 35], [36, 42], [43, 48]]
        p_hal = np.array([0.05, 0.94, 0.91, 0.10, 0.88, 0.92], dtype=np.float32)
        spans = merge_hallucinated_spans(resp, [0, 1, 2, 3, 4, 5], offsets, p_hal, threshold=0.5)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0].text, "$4.8 million")
        self.assertEqual(spans[1].text, "covers flood")
        self.assertAlmostEqual(spans[0].max_prob, 0.94, places=4)


if __name__ == "__main__":
    unittest.main()
