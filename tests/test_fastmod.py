"""Small synthetic cases for the private moderation study."""

import unittest
from importlib.util import find_spec
from io import BytesIO

import numpy as np
from scipy.special import expit

from experiments.quality import fastmod as fm
from experiments.quality.fastmod_rank import rank
from experiments.quality.fastmod_report import queue


class FastModTests(unittest.TestCase):
    def test_stats_treat_both_reasons_as_restricted(self):
        rows = [{"truth": t} for t in ("SAFE", "SAFE", "REJECT", "ADULT")]
        v = fm.stats(rows, np.array([True, False, True, False]))
        self.assertEqual(v["precision"], 0.5)
        self.assertEqual(v["f1"], 0.5)
        self.assertEqual(v["adult"]["missed"], 1)
        self.assertEqual(v["good_retained"], 1)

    def test_recall_cutoff_accounts_for_ties_and_veto(self):
        truth = np.array(["REJECT"] * 50 + ["ADULT"] * 15 + ["SAFE"] * 2)
        risk = np.arange(len(truth), dtype=float)
        risk[2] = 1
        risk[50] = -1
        veto = np.zeros(len(truth), bool)
        self.assertEqual(fm.thresholds(risk, truth, veto)["r98"], -1)
        veto[50] = True
        t = fm.thresholds(risk, truth, veto)
        self.assertEqual(t["r98"], 1)
        self.assertEqual(t["r99"], 0)
        self.assertEqual((veto | (risk >= t["r98"])).sum(), len(truth) - 1)

    def test_logistic_is_stationary_on_training_rows(self):
        x = np.column_stack([np.ones(6), [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]])
        y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
        train = np.arange(5)
        w = fm.logistic(x, y, train)
        self.assertLess(
            np.linalg.norm(x[train].T @ (expit(x[train] @ w) - y[train]) + 0.8 * w),
            1e-4,
        )
        y[-1] = 0
        np.testing.assert_array_equal(w, fm.logistic(x, y, train))

    @unittest.skipUnless(find_spec("sklearn"), "Use experiments/quality/python.sh")
    def test_outer_and_inner_folds_are_disjoint(self):
        labels = np.tile(np.repeat(["SAFE", "REJECT", "ADULT"], 2), 20)
        ix = np.arange(len(labels))
        groups = ix // 2
        veto = ix % 7 == 0
        flags = ix % 14 == 0
        calls = []

        def predict(x, y, train, test):
            self.assertTrue(set(groups[train]).isdisjoint(groups[test]))
            calls.append((set(train), set(test)))
            return x[test]

        _, masks, _, assigned = fm.crossfit(
            ix, labels, groups, veto, predict=predict, thematic=flags
        )
        self.assertTrue(masks["r98"][veto].all())
        self.assertTrue(masks["soft_r98"][flags].all())
        self.assertEqual(len(calls), 25)
        for i in range(5):
            train, test = calls[i * 5 + 4]
            self.assertEqual(test, set(ix[assigned == i]))
            for a, b in calls[i * 5 : i * 5 + 4]:
                self.assertEqual(a | b, train)

    def test_review_budget_sorted_inside_each_fold(self):
        scores = np.tile([0, 1], 5) + np.repeat(np.arange(5) * 100, 2)
        groups = np.repeat(np.arange(5), 2)
        curve = queue(scores, groups, np.tile([True, False], 5))
        self.assertEqual(curve[10], [5, 5])
        self.assertEqual(curve[-1], [10, 5])

    def test_rank_preserves_mandatory_flags(self):
        stream = BytesIO()
        np.savez(stream, name="linear_fast", weights=np.ones(4), r98=100)
        stream.seek(0)
        parts = {key: np.ones((2, 1)) for key in ["meta", "vision", "text"]}
        _, held = rank(stream, parts, [True, False])
        self.assertEqual(held.tolist(), [True, False])
