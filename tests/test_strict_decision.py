"""Synthetic cases for the two-stage Decision trial. Does not require checkpoints."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.quality import strict_decision as run
from experiments.quality import strict_decision_eval as score


def example(label, risk, small=0.1, flagged=False):
    return {
        "truth": label,
        "risk": risk,
        "small": small,
        "flags": ["flag"] if flagged else [],
        "seconds": 0.1,
    }


class DecisionTests(unittest.TestCase):
    def test_large_run_requires_approval_before_loading_data(self):
        with patch.object(run, "inputs") as inputs, self.assertRaises(PermissionError):
            run.run("intern", 1500)
        inputs.assert_not_called()

    def test_limit_calibration(self):
        with self.assertRaises(ValueError):
            score.select([example("SAFE", 0.1)] * 1500)

    def test_grid_boundary_and_rules(self):
        rows = [
            example("ADULT", 0.301),
            example("REJECT", 0.01, flagged=True),
            example("REJECT", 0.10, small=0.25),
            example("SAFE", 0.30),
            example("SAFE", 0.29),
        ]
        self.assertEqual(score.fit(rows, None), 0.10)
        self.assertEqual(score.fit(rows, 0.25), 0.30)
        self.assertEqual(score.decisions(rows, 0.25, 0.30), [True] * 4 + [False])
        with patch.object(score, "timing", return_value=(0, 0)):
            report = score.measure(rows, 0.25, 0.30)
        self.assertEqual(report["sent"], 3)
        self.assertEqual(report["extra_caught"], 1)
        self.assertEqual(report["restricted"]["missed"], 0)
        self.assertEqual(report["good_retained"], 1)

    @patch.object(score, "timing", return_value=(0, 0))
    def test_selection_rejects_empty_or_unhelpful_gate(self, _):
        safe = [example("SAFE", 0.2)] * 163
        bad = [example("REJECT", 0.01)] * 29
        self.assertFalse(score.select(safe + bad)["qualified"])
        with self.assertRaises(ValueError):
            score.fit(safe, None)

    @patch.object(score, "timing", return_value=(0, 0))
    def test_cascade_can_qualify_when_single_does_not(self, _):
        rows = (
            [example("SAFE", 0.2)] * 163
            + [example("REJECT", 0.01, small=0.26)] * 18
            + [example("ADULT", 0.3)] * 11
        )
        report = score.select(rows)
        self.assertTrue(report["qualified"])
        self.assertNotIn("single", report["policies"])
        self.assertEqual(
            report["policies"]["cascade"], {"small": 0.25, "threshold": 0.3}
        )
        self.assertEqual(report["policies"]["strict"], {"small": 0.2, "threshold": 0.3})
        self.assertEqual(report["cascade"]["extra_caught"], 11)

    def test_gate_requires_exact_pilot_and_same_profile(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "WORK", Path(tmp)),
            patch.object(run, "REPORT", Path(tmp)),
        ):
            path = Path(tmp) / "intern-192.jsonl"
            path.write_text("test data")
            selection = Path(tmp) / "intern-selection.json"
            report = {
                "model": "intern",
                "profile": {"side": 512},
                "input": run.INPUTS[192],
                "scores_sha256": run.digest(path),
                "qualified": True,
                "policies": {"single": {"small": None, "threshold": 0.15}},
            }
            selection.write_text(json.dumps(report))
            self.assertEqual(
                run.transfer("intern", report["profile"]), run.digest(selection)
            )
            with self.assertRaises(ValueError):
                run.transfer("intern", {"side": 256})
            path.write_text("different")
            with self.assertRaises(ValueError):
                run.transfer("intern", report["profile"])

    def test_incomplete_or_mixed_scores(self):
        self.assertEqual(run.QUESTIONS_RU.keys(), run.jev.QUESTIONS.keys())
        rows = [{"sha256": "a"}]
        prediction = {
            "sha256": "a",
            "config": "run",
            "seconds": 0.1,
            "scores": dict.fromkeys(run.jev.QUESTIONS, 0.1),
        }
        run.check(rows, [prediction], "run")
        for records in (
            [],
            [dict(prediction, config="other")],
            [dict(prediction, seconds=float("nan"))],
            [dict(prediction, scores={"adult": 0.5})],
        ):
            with self.assertRaises(ValueError):
                run.check(rows, records, "run")


class FusionTests(unittest.TestCase):
    def test_topic_scale_and_margin(self):
        import numpy as np

        from experiments.quality.strict_decision_fusion import normalize

        values = np.array([[[0.1, 0.4]], [[0.3, 0.5]], [[0.15, 0.9]], [[0.1, 0.6]]])
        train = np.array([True, True, True, False])
        positive = np.array([False, True, True, False])
        blocked, config = normalize(values, train, positive, 0)
        self.assertEqual(blocked[:3].tolist(), [False, True, True])
        other = values.copy()
        other[-1] = 0.99
        self.assertEqual(normalize(other, train, positive, 0)[1], config)
        rescaled = normalize(values * [0.1, 0.4] + 0.15, train, positive, 0)[0]
        self.assertTrue(np.all(rescaled == blocked))
        cautious, _ = normalize(values, train, positive, 0.25)
        self.assertTrue(np.all(cautious[blocked]))

    def test_constant_topic_aborts(self):
        import numpy as np

        from experiments.quality.strict_decision_fusion import normalize

        mask = np.ones(3, dtype=bool)
        with self.assertRaises(ValueError):
            normalize(np.ones((3, 2, 6)), mask, mask, 0.25)


class TopicTests(unittest.TestCase):
    def test_require_two_during_fit_only(self):
        import numpy as np

        from experiments.quality.strict_decision_topics import cuts

        scores = np.array(
            [
                [0.505, 0.301, 0.1],
                [0.12, 0.35, 0.55],
                [0.12, 0.11, 0.11],
                [0.15, 0.2, 0.26],
            ]
        )
        positive = np.array([True, True, False, False])
        t = cuts(scores, positive)
        self.assertTrue(((scores[positive] >= t).sum(axis=1) >= 2).all())
        self.assertFalse((scores[~positive] >= t).any())
        self.assertTrue((t <= 0.60).all())
        self.assertEqual((np.array([t[0], 0.0, 0.0]) >= t).sum(), 1)
        self.assertTrue((np.array([t[0], 0.0, 0.0]) >= t).any())

    def test_folds_have_no_repeated_pilot_items(self):
        from experiments.quality.strict_decision_topics import partitions

        rows = [
            {
                "sha256": str(i),
                "truth": "SAFE" if i < 163 else "ADULT" if i < 174 else "REJECT",
            }
            for i in range(192)
        ]
        parts = list(partitions(rows))
        self.assertEqual(len(parts), 31)
        for group in parts:
            self.assertEqual(set(group), set(range(5)))
            self.assertEqual(sum((group == i).sum() for i in range(5)), 192)
            self.assertTrue(
                all(2 <= (group[163:174] == i).sum() <= 3 for i in range(5))
            )
