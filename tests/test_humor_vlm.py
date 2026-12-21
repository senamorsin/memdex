"""Synthetic VLM checks. No files, models or network requests."""

import importlib.util
import unittest

import numpy as np

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import humor_compare, humor_vlm


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class HumorVLM(unittest.TestCase):
    def test_examples_are_excluded_from_all_variants(self):
        answers = np.array(
            [[1] * 5] * 5
            + [[0] * 5] * 4
            + [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1] + [np.nan] * 4]
        )
        shots, query = humor_vlm.partitions(answers)
        self.assertEqual(shots["zero"], [])
        self.assertEqual(len(shots["strict"]), 8)
        self.assertEqual(sum(label for _, label in shots["strict"]), 4)
        for i, label in shots["strict"]:
            self.assertTrue((answers[i] == label).all())
        self.assertLess(set(shots["strict"]), set(shots["five"]))
        self.assertCountEqual(shots["five"], [(i, int(i < 5)) for i in range(10)])
        np.testing.assert_array_equal(query, [10, 11])

    def test_margin_uses_both_binary_tokens(self):
        tokens = [{"token": "1", "logprob": -0.5}, {"token": "0", "logprob": -2}]
        logs = {"content": [{"top_logprobs": tokens}]}
        reply = {"choices": [{"logprobs": logs}]}
        self.assertEqual(humor_vlm.binary_margin(reply), 1.5)
        tokens.pop()
        with self.assertRaises(ValueError):
            humor_vlm.binary_margin(reply)

    def test_checkpoint_matches_protocol_and_query(self):
        scores = {"3": 2, "2": 1}
        state = {"stamp": "run", "scores": scores}
        checked = humor_compare.checked
        np.testing.assert_array_equal(checked(state, "run", [2, 3]), [1, 2])
        for stamp, query in (("other", [2, 3]), ("run", [2]), ("run", [2, 4])):
            with self.assertRaises(ValueError):
                checked(state, stamp, query)
        scores["3"] = np.inf
        with self.assertRaises(ValueError):
            checked(state, "run", [2, 3])

    def test_equal_ranks_cancel_opposite_predictions_despite_scale(self):
        labels = np.array([0, 0, 1, 1])
        raw = {"v2": -100 * labels, "five": labels, "zero": labels, "strict": labels}
        result = humor_compare.assess(labels[:, None], raw, samples=20)
        self.assertEqual(result["auc"]["mixed"], 0.5)
        self.assertEqual(result["delta_ci95"], [1, 1])
