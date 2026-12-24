"""Small score arrays, no models, media or private labels required."""

import unittest

import numpy as np

from experiments.quality import jev_errors as audit
from experiments.quality import jev_targets as target


class CutTests(unittest.TestCase):
    def test_equal_risks_never_split_across_decisions(self):
        risk = np.array([0.3, 0.3, 0.1, 0.1, 0.05])
        truth = np.array(["REJECT", "SAFE", "SAFE", "ADULT", "SAFE"])
        veto = np.array([False, False, False, True, False])
        t = target.cuts(risk, truth, veto)
        self.assertEqual(t["r95"], 0.3)
        self.assertGreater(t["p75"], 0.3)
        self.assertEqual((veto | (risk >= t["p75"])).sum(), 1)

    def test_each_cut_is_optimal_on_inner_rows(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            risk = rng.integers(0, 20, size=100) / 20
            truth = np.array(["SAFE"] * 40 + ["REJECT"] * 40 + ["ADULT"] * 20)
            y = truth != "SAFE"
            veto = rng.random(100) < 0.1
            thresholds = target.cuts(risk, truth, veto)
            masks = veto | (risk[None, :] >= np.r_[1.0, np.unique(risk)][:, None])
            counts = masks.sum(1)
            tp = masks @ y.astype(int)
            target95 = veto | (risk >= thresholds["r95"])
            self.assertEqual(target95.sum(), counts[tp >= 57].min())
            ok = (counts > 0) & (4 * tp >= 3 * counts)
            if ok.any():
                chosen = veto | (risk >= thresholds["p75"])
                self.assertEqual((chosen & y).sum(), tp[ok].max())
                self.assertGreaterEqual((chosen & y).sum() / chosen.sum(), 0.75)

    def test_no_free_observations(self):
        risk = np.array([0.5, 0.9])
        t = target.cuts(risk, np.array(["SAFE", "REJECT"]), np.ones(2, bool))
        self.assertGreater(t["both95"], 0.9)

    def test_false_positive_overlap(self):
        hits = np.array(
            [
                [1, 1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 1],
            ],
            bool,
        )
        safe = np.array([True, True, True, False])
        result = audit.causes(hits, hits * 0.25, safe)
        self.assertEqual(result["politics_extremism_only"], 2)
        self.assertEqual(result["politics_extremism_both_only"], 1)
        self.assertEqual(result["only_one"]["extremism"], 1)
        self.assertEqual(result["fp"], 3)

    def test_review_is_not_counted_as_a_correct_prediction(self):
        truth = np.array(["SAFE", "REJECT", "SAFE", "ADULT", "SAFE"])
        v = target.triage(
            truth,
            {
                "certain": np.array([0, 1, 0, 0, 0], bool),
                "guard": np.array([0, 1, 1, 1, 0], bool),
            },
        )
        self.assertEqual(v["review_count"], 2)
        self.assertEqual(v["required_tp_in_review"], 1)
        self.assertEqual(v["allowed_fp_in_review_at_minimum_tp"], 0)
