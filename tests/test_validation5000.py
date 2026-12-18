import json
import unittest

import numpy as np

from experiments.validation5000_metrics import comparisons, rank, values
from experiments.validation5000_select import SPEC, select, target_positions


class ValidationTests(unittest.TestCase):
    def test_exact_target_and_cutoffs(self):
        ids = list(range(100))
        self.assertEqual(rank(9000, ids, set(ids)), 101)
        with self.assertRaises(ValueError):
            rank(2, [1] * 100, set(ids))
        metrics = values([1, 4, 12, 13, 100, 101])
        self.assertEqual(metrics["hit@12_count"], 3)
        self.assertEqual(metrics["hit@100_count"], 5)
        self.assertAlmostEqual(metrics["mrr@10"], 1.25 / 6)
        self.assertEqual(metrics["hit@10"], metrics["recall@10"])

    def test_pairing(self):
        out = comparisons([4, 13, 2], [15, 11, 3], np.random.default_rng(42))
        self.assertEqual(out["hit@12"]["delta"], 0)
        self.assertEqual(out["hit@12"]["gains"], 1)
        self.assertEqual(out["hit@12"]["losses"], 1)

    def test_top_and_tail(self):
        scores = np.tile(np.arange(100, 0, -1), (6, 1))
        logits = np.tile(np.arange(20), (6, 1))
        positions = np.array([1, 2, 20, 21, 100, 101])
        np.testing.assert_array_equal(
            target_positions(scores, logits, positions, 1, False),
            [20, 19, 1, 21, 100, 101],
        )
        np.testing.assert_array_equal(
            target_positions(scores, logits, positions, 1, True),
            [1, 20, 2, 21, 100, 101],
        )

    def test_selection_does_not_read_heldout_targets(self):
        dev = np.arange(5000) < 3000
        cfg = json.loads(SPEC.read_text())["dev_search"]
        scores = np.tile(np.arange(100, 0, -1), (5000, 1))
        logits = np.tile(np.arange(20), (5000, 1))
        positions = np.repeat(20, 5000)
        first = select(dev, cfg, scores, logits, positions)
        positions[~dev] = 1
        self.assertEqual(first, select(dev, cfg, scores, logits, positions))
        self.assertFalse(first[0]["keep_first"])
