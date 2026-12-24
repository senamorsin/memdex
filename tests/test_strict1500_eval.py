"""Small fixtures for the 1,500-row cascade audit."""

import unittest

from experiments.quality.strict1500_eval import audit, near_indices, stage, topics


class CascadeAuditTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "truth": "SAFE",
                "flags": ["vision"],
                "small": 0.1,
                "big": None,
                "seconds4b": 0,
            },
            {
                "truth": "REJECT",
                "topic": "politics",
                "flags": [],
                "small": 0.3,
                "big": None,
                "seconds4b": 0,
            },
            {
                "truth": "REJECT",
                "topic": "politics",
                "flags": [],
                "small": 0.1,
                "big": 0.2,
                "seconds4b": 1,
            },
            {
                "truth": "ADULT",
                "topic": "age",
                "flags": [],
                "small": 0.26,
                "big": 0.1,
                "seconds4b": 2,
            },
            {"truth": "SAFE", "flags": [], "small": 0.2, "big": 0.19, "seconds4b": 3},
        ]
        self.primary = {"small": 0.3, "big": 0.2}

    def test_exact_thresholds_and_whole_sample_denominator(self):
        results = audit(self.rows, **self.primary)
        self.assertEqual(results["sent_to_4b"], 3)
        self.assertEqual(results["seconds4b"], 6)
        self.assertEqual(results["passed"], 2)
        self.assertEqual(results["good_hidden"], 1)
        self.assertEqual(results["good_retained"], 1)
        self.assertEqual(results["restricted"]["recall"], 2 / 3)
        self.assertEqual(results["reject"]["recall"], 1.0)
        self.assertEqual(results["adult"]["missed"], 1)
        self.assertEqual(results["by_stage"]["4b"], {"REJECT": 1})
        self.assertEqual(topics(self.rows, self.primary)["age"]["missed"], 1)

    def test_stricter_replay_skips_some_4b_calls(self):
        alternative = audit(self.rows, small=0.25, big=0.2)
        self.assertEqual(alternative["sent_to_4b"], 2)
        self.assertEqual(alternative["seconds4b"], 4)
        self.assertEqual(alternative["restricted"]["missed"], 0)

    def test_missing_4b_is_not_a_pass(self):
        with self.assertRaises(ValueError):
            stage(self.rows[1], small=0.31, big=0.2)
        self.assertEqual(stage(self.rows[1], small=0.31), "pass")

    def test_pilot_and_internal_near_matches(self):
        rows = [{"sha256": k} for k in "abc"]
        hashes = {"old": 0, "a": 0xFF, "b": 0xFFFFF, "c": 0xFFFFE}
        self.assertEqual(near_indices(rows, {"old"}, hashes), {0, 2})
        with self.assertRaises(ValueError):
            near_indices(rows, {"b", "old"}, hashes)
