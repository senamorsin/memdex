"""No withheld responses may influence a fit, even on shared memes."""

import importlib.util
import unittest

import numpy as np
from scipy.sparse import csr_matrix

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import humor_ablation as ab


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class HumorAblation(unittest.TestCase):
    def test_masking_and_removing_empty_items_are_equivalent(self):
        rng = np.random.default_rng(42)
        answers = rng.integers(2, size=(18, 5)).astype(float)
        answers[0, 1:] = np.nan
        x = rng.normal(size=(18, 4))
        data = answers, rng.normal(size=18), csr_matrix(x), x @ x.T
        fit, test = np.arange(15), np.arange(15, 18)
        before = ab.predict(data, fit, test, (0,))
        answers[:, 0] = 1 - answers[:, 0]
        answers[test] = 1 - answers[test]
        after = ab.predict(data, fit[1:], test, (0,))
        np.testing.assert_allclose(before, after)

    def test_same_score_has_zero_bootstrap_difference_even_with_ties(self):
        y = np.array([[0, 1], [1, 1], [0, 0], [0, 1]] * 10)
        values = np.arange(len(y)) % 3
        self.assertEqual(ab.contrast(y, [values, values * 2], 100), [[0, 0], [0, 0]])
