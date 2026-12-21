"""Synthetic trials only. No questionnaire or inference server needed."""

import importlib.util
import unittest

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import school_rubric as school


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class SchoolRubric(unittest.TestCase):
    def test_require_all_scores_and_preserve_order(self):
        tokens = [
            {"token": t, "logprob": p}
            for t, p in zip("3241", [-0.4, -3.0, -2.0, -1.2], strict=True)
        ]
        out = {
            "usage": {"completion_tokens": 1},
            "choices": [{"logprobs": {"content": [{"top_logprobs": tokens}]}}],
        }
        values = school.probabilities(out)
        self.assertAlmostEqual(sum(values), 1)
        self.assertEqual(school.reason(values), "adult_life")
        self.assertEqual(school.reason([0.4, 0.1, 0.1, 0.4]), "keep")
        tokens.pop()
        with self.assertRaises(ValueError):
            school.probabilities(out)

    def test_separate_uncertainty_and_incorrect_exclusions(self):
        x = {"a": "video", "b": "keep", "c": "keep", "d": "unsure", "e": "greeting"}
        y = dict(x, c="adult_life")
        decisions = {
            "a": "greeting",
            "b": "adult_life",
            "c": "video",
            "d": "keep",
            "e": "keep",
        }
        result = school.compare_audit([x, y], decisions)
        self.assertEqual(result["uncertain"], 2)
        self.assertEqual(result["agreed"], 3)
        self.assertEqual(result["to_remove"], 2)
        self.assertEqual(result["caught"], 1)
        self.assertEqual(result["wrongly_removed"], 1)
        self.assertEqual(result["confusion"]["video"]["greeting"], 1)
        with self.assertRaises(ValueError):
            school.compare_audit([x, y], {})

    def test_wrong_category_is_distinct_from_keep(self):
        values = {
            "a": [0.05, 0.5, 0.2, 0.25],
            "b": [0, 0, 0, 1],
            "c": [0.4, 0, 0.2, 0.4],
        }
        result = school.assessment({"a": 1, "b": 0, "c": 1}, values, 1)
        self.assertEqual(result["suggested"]["by_yes"], [0, 1])
        self.assertEqual(result["by_reason"], {"greeting": 1, "keep": 2})
