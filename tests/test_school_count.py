"""Dry-run counts on a synthetic, bilingual catalogue."""

import importlib.util
import unittest
from unittest.mock import patch

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import school_count as trial


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class SchoolCount(unittest.TestCase):
    def setUp(self):
        self.pool = {
            "a": ("ru", "likee поздравляю коллег"),
            "b": ("en", "happy birthday поздравление в офисе"),
            "c": ("ru", "начальник и учитель"),
            "d": ("ru", "контрольная по математике"),
            "e": ("en", "funny cat"),
            "f": ("ru", "зарплата"),
        }
        self.routes = trial.route(self.pool)
        self.scores = {"a": 0.1, "b": 1.5, "c": -1, "d": 3, "f": 0}

    def test_priority_and_no_double_count(self):
        self.assertEqual(
            self.routes,
            {"a": "clip", "b": "wish", "c": "office", "d": "school", "f": "office"},
        )
        stats = trial.counts(self.pool, self.routes, self.scores)
        self.assertEqual(stats["all"]["proposed"], 2)
        self.assertEqual(stats["all"]["remaining"], 4)
        self.assertEqual(stats["all"]["including_control"], 3)
        self.assertEqual(stats["en"]["proposed"], 1)
        self.assertEqual(stats["ru"]["proposed"], 1)
        self.assertEqual(stats["all"]["topics"]["office"], {"checked": 2, "yes": 0})

    def test_reject_partial_extra_and_invalid_results(self):
        for invalid in (
            {"a": 0.1},
            dict(self.scores, e=2),
            dict(self.scores, a=float("nan")),
        ):
            with self.assertRaises(ValueError):
                trial.counts(self.pool, self.routes, invalid)

    def test_same_positive_margin_and_same_question_as_pilot(self):
        with patch.object(
            trial.school, "target_scores", return_value=self.scores.items()
        ):
            actual = trial.school.targeted(self.routes)
        self.assertEqual(
            actual,
            {
                "a": "video",
                "b": "greeting",
                "c": "keep",
                "d": "adult_life",
                "f": "keep",
            },
        )
