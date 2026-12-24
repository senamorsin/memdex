"""Metrics and score integrity on invented labels. No models or pictures are loaded."""

import unittest

from experiments.quality.strict_jev import PRIMARY, QUESTIONS, valid
from experiments.quality.strict_jev_eval import evaluate


class JevAuditTest(unittest.TestCase):
    def test_require_every_topic(self):
        clean = dict.fromkeys(QUESTIONS, 0.0)
        self.assertEqual(valid(clean), clean)
        for risk in (-1, 1.01, float("inf"), float("nan"), None, False):
            with self.assertRaises(ValueError):
                valid(clean | {"hate": risk})
        clean.pop("sexual")
        with self.assertRaises(ValueError):
            valid(clean)

    def test_output_is_a_gate(self):
        refs = [{"truth": x} for x in ("REJECT", "ADULT", "SAFE", "SAFE")]
        metrics = evaluate(refs, [True, False, True, False])
        self.assertEqual(metrics["reject"]["missed"], 0)
        self.assertEqual(metrics["restricted"]["missed"], 1)
        self.assertEqual(metrics["restricted"]["recall"], 0.5)
        self.assertEqual(metrics["good_retained"], 1)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["blocked"], 2)
        with self.assertRaises(ValueError):
            evaluate(refs, [True])
        with self.assertRaises(ValueError):
            evaluate(refs, [True, None, True, False])

    def test_unrepresented_categories(self):
        values = evaluate([{"truth": "SAFE"}], [False])
        self.assertIsNone(values["precision"])
        self.assertIsNone(values["reject"]["recall"])

    def test_one_signal_blocks(self):
        risks = dict.fromkeys(QUESTIONS, 0.0) | {"politics": PRIMARY}
        self.assertTrue(max(valid(risks).values()) >= PRIMARY)
