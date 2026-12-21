"""Small synthetic panels, no questionnaire or stored answers."""

import importlib.util
import json
import unittest

import numpy as np

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from sklearn.metrics import cohen_kappa_score, roc_auc_score

    from experiments.quality import humor_agreement as ha


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class HumorAgreement(unittest.TestCase):
    def test_paired_votes_ties_and_partial_panel(self):
        panel = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 0, 0, 1],
                [1, 0, 0, 0, 0],
            ]
        )
        scores = np.array([0, 0, 1, 2, 1, 1])
        votes = np.vstack([panel, [1, 0, np.nan, 0, 1]])
        out = ha.evaluate(votes, np.r_[scores, 1000], samples=25)
        self.assertEqual(out["memes"], 6)
        self.assertEqual(out["yes_counts_0_to_5"], [1] * 6)
        self.assertEqual(len(out["pairs"]), 10)
        self.assertEqual(len(out["omit"]), 15)
        self.assertAlmostEqual(out["all"]["agreement"]["estimate"], 2 / 3)
        self.assertAlmostEqual(out["all"]["fleiss"]["estimate"], 1 / 3)
        for row in out["pairs"]:
            i, j = np.array(row["pair"]) - 1
            self.assertAlmostEqual(
                row["cohen"]["estimate"], cohen_kappa_score(panel[:, i], panel[:, j])
            )
        for row in [out["all"], *out["omit"]]:
            keep = np.delete(panel, [k - 1 for k in row.get("excluded", [])], axis=1)
            ref = roc_auc_score(keep.ravel(), np.repeat(scores, keep.shape[1]))
            self.assertAlmostEqual(row["auc"]["estimate"], ref)
        json.dumps(out, allow_nan=False)

    def test_held_out_preferences_are_not_used_for_selection(self):
        a = np.array([0, 0, 1, 1])
        b = 1 - a
        folds = [
            (np.array([0, 1]), np.array([2, 3])),
            (np.array([2, 3]), np.array([0, 1])),
        ]
        _, matches, chosen = ha.select_oof(
            [(a, a), (b, b)], np.full((1, 4), 0.25), folds
        )
        self.assertEqual(chosen, [1, 0])
        np.testing.assert_array_equal(matches, [[0, 0, 0, 0]])

    def test_constant_panels(self):
        out = ha.evaluate(np.ones((10, 5)), np.arange(10), samples=10)
        self.assertEqual(out["unanimous"], 10)
        self.assertIsNone(out["all"]["fleiss"]["estimate"])
        self.assertIsNone(out["all"]["auc"]["estimate"])
        self.assertEqual(out["omit"][0]["agreement"]["delta_ci95"], [0.0, 0.0])
        json.dumps(out, allow_nan=False)
