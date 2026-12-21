"""Synthetic decisions only. No local model or live questionnaire needed."""

import importlib.util
import unittest
from unittest.mock import patch

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import humor_rubric as rubric


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class HumorRubric(unittest.TestCase):
    def test_compare_literal_and_forced_without_fitting_a_threshold(self):
        labels = {"a": 0, "b": 1, "c": 1, "d": 0}
        scores = {"a": -1, "b": 0, "c": 1, "d": 0}
        result = rubric.evaluate(labels, scores, raters=1, shortlist=2)
        self.assertEqual(result["suggested"]["by_yes"], [1, 0])
        self.assertEqual(result["lowest_including_ties"]["by_yes"], [2, 1])
        self.assertEqual(result["auc_any_yes"], 0.875)

    def test_editorial_and_group_votes_have_separate_denominators(self):
        personal = {"a": 1, "b": 0, "c": 0}
        group = {"a": 0, "d": 1, "e": 2, "f": 3, "g": 5}
        scores = {k: 1.0 for k in personal.keys() | group.keys()}
        scores.update(a=-1, d=-1, g=-1)
        result = rubric.report(personal, group, {"rule": scores})
        self.assertEqual(result["overlap"], 1)
        self.assertEqual(result["editorial"]["rule"]["suggested"]["by_yes"], [0, 1])
        self.assertEqual(
            result["five_votes"]["rule"]["suggested"]["by_yes"], [1, 1, 0, 0, 0, 1]
        )
        with self.assertRaises(ValueError):
            rubric.report(personal, group, {"rule": {"a": 0.1}})

    def test_abstention_does_not_count_as_successful_removal(self):
        result = rubric.evaluate(
            {"a": 0, "b": 0}, {"a": 1, "b": 1}, raters=1, shortlist=1
        )
        self.assertIsNone(result["auc_any_yes"])
        self.assertEqual(result["suggested"]["n"], 0)
        with self.assertRaises(ValueError):
            rubric.evaluate({"a": 0}, {"a": float("nan")}, raters=1, shortlist=1)

    def test_no_decision_in_prompt(self):
        row = {
            "image_path": "test",
            "ocr_clean": "Кот",
            "answer": "omit",
            "arm": "control",
        }
        with patch.object(rubric.humor_vlm, "encode_image", return_value="test"):
            for name in rubric.PROMPTS:
                msg = rubric.question(row, name)
                self.assertNotIn("omit", str(msg))
                self.assertNotIn("control", str(msg))
                self.assertTrue(
                    msg["content"][-1]["text"].endswith(
                        "приём?" if name == "mechanism" else "убрать?"
                    )
                )
