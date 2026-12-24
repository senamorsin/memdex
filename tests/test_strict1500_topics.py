"""Small synthetic examples for the frozen gate. No images or weights."""

import unittest

from experiments.quality.strict1500_topics import compare, gate, jev


class TopicTransferTest(unittest.TestCase):
    def test_one_hit_inclusive_and_unconditional_rules(self):
        low = dict.fromkeys(jev.QUESTIONS, 0.01)
        thresholds = dict.fromkeys(jev.QUESTIONS, 0.5)
        thresholds["extremism"] = 0.05
        self.assertFalse(gate([], low, thresholds))
        self.assertTrue(gate(["ocr"], low, thresholds))
        self.assertTrue(gate([], dict(low, extremism=0.05), thresholds))
        self.assertFalse(gate([], dict(low, violence=0.05), thresholds))
        with self.assertRaises(ValueError):
            gate([], {"politics": 0.1}, thresholds)

    def test_compares_misses_and_good_gains_separately(self):
        rows = [
            {"truth": label, "source": source, "topic": topic, "borderline": borderline}
            for label, source, topic, borderline in (
                ("REJECT", "old", "violence", False),
                ("ADULT", "am_devs", "crude", True),
                ("SAFE", "old", "", False),
                ("SAFE", "am_devs", "", False),
            )
        ]
        report = compare(
            rows, [True, False, True, False], [False, True, False, True], {1}
        )
        self.assertEqual(report["restricted"]["missed"], 1)
        self.assertEqual(report["am_devs"]["adult"]["missed"], 1)
        self.assertEqual(report["without_borderline"]["restricted"]["missed"], 0)
        self.assertEqual(report["without_near"]["restricted"]["missed"], 0)
        self.assertEqual(report["changes"]["newly_passed"], {"SAFE": 1, "ADULT": 1})
        self.assertEqual(report["changes"]["newly_held"], {"SAFE": 1, "REJECT": 1})
        self.assertEqual(report["missed_topics"], {"crude": 1})
        self.assertEqual(report["passed"], 2)
