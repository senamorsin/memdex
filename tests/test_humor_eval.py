"""Small synthetic checks for the team humor ranking evaluation."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from sklearn.metrics import roc_auc_score

    from experiments.quality import humor_eval as he


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class HumorEval(unittest.TestCase):
    def test_scale_from_inner_predictions_only(self):
        fit, test = np.arange(10), np.arange(10, 12)
        inner = {name: np.array([4.0, 6.0]) for name in he.WEIGHTS}
        values = {name: np.array([7.0, 1000.0]) for name in he.WEIGHTS}
        data = (None,)
        with (
            patch.object(he, "crossfit", return_value=inner) as crossfit,
            patch.object(he, "predict", return_value=values),
        ):
            out = he.held_out(data, fit, test)
            crossfit.assert_called_once_with(data, fit)
            self.assertAlmostEqual(out["blend"][0], 10.0)
            with self.assertRaises(ValueError):
                he.held_out(data, fit, fit)

    def test_weighted_ties_and_paired_bootstrap(self):
        votes = np.array([[0, 1], [1, np.nan], [0, np.nan], [1, 0]])
        baseline = np.array([1.0, 1.0, 0.0, 0.2])
        rows, people = np.where(np.isfinite(votes))
        expected = roc_auc_score(
            votes[rows, people],
            baseline[rows],
            sample_weight=1 / np.bincount(rows)[rows],
        )
        self.assertAlmostEqual(he.auc(votes, baseline), expected)
        scores = {"v2": baseline, "blend": baseline * 3}
        interval = he.bootstrap(votes, scores, samples=100)
        self.assertEqual(interval["ci95"]["delta"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            he.bootstrap(np.zeros_like(votes), scores, samples=10)

    def test_missing_outer_predictions(self):
        subset = np.arange(4)
        folds = [(subset[2:], subset[:2])]
        with (
            patch.object(he, "held_out", return_value={"blend": np.ones(2)}),
            self.assertRaises(ValueError),
        ):
            he.oof(None, subset, folds)
