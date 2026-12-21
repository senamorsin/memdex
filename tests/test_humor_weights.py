"""Weighted training must not change the test labels or the unit mass of a meme."""

import importlib.util
import unittest

import numpy as np
from scipy.sparse import csr_matrix

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import humor_weights as hw


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class HumorWeights(unittest.TestCase):
    def test_partial_votes_unanimity_and_singletons(self):
        answers = np.array([[1, np.nan, 0], [1, 1, 1], [np.nan, 0, np.nan]])
        np.testing.assert_allclose(
            hw.targets(answers, np.array([3, 5, 1])), [0.75, 1, 0]
        )
        np.testing.assert_allclose(
            hw.targets(answers, np.ones(3)), np.nanmean(answers, axis=1)
        )

    def test_only_shared_votes_set_weights(self):
        x = np.array([[0, 0, 0, 0, 1], [1, 1, 1, 1, 0]] * 4)
        w = hw.weights(x)
        self.assertAlmostEqual(w["kappa"].sum(), 1)
        self.assertGreater(w["kappa"][0], w["kappa"][4])
        self.assertGreater(w["kappa"][4], 0)
        extra = np.array([[1, 0, np.nan, 0, 1]] * 20)
        alt = hw.weights(np.vstack((x, extra)))
        for key in w:
            np.testing.assert_allclose(w[key], alt[key])

    def test_test_votes_do_not_change_any_held_out_predictions(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, size=(40, 5)).astype(float)
        x = rng.normal(size=(40, 8))
        data = y, rng.normal(size=40), csr_matrix(x), x @ x.T
        a, b = np.arange(20), np.arange(20, 40)
        folds = [(a, b), (b, a)]
        before = hw.crossfit(data, folds)
        y[b] = 1 - y[b]
        after = hw.crossfit(data, folds)
        np.testing.assert_allclose(before[:, :, b], after[:, :, b])
