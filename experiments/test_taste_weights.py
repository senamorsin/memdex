"""Verify Search.taste with a tiny in-memory catalogue and no model weights."""
import unittest

import numpy as np

from src.final_search import Search


class TasteWeights(unittest.TestCase):
    def setUp(self):
        self.search = Search.__new__(Search)
        tags = [["learned"] for _ in range(10)] + [["chosen"], ["learned"], []]
        self.search.items = [[str(i), ts, 0, "", .4] for i, ts in enumerate(tags)]
        self.search.where = {item[0]: i for i, item in enumerate(self.search.items)}
        self.search.humor = np.repeat(
            np.array([0.] * 10 + [.25, .5, .75])[:, None], 12, axis=1
        )
        self.search.row = lambda _: bytes([255] * 10 + [10, 90, 50])
        # Ten tied examples occupy ranks 3..12. The last three items have
        # different orderings in the two channels, so a weight swap is visible.
        self.s = np.array([7.5] * 10 + [0, 2, 1]) / 12
        self.j = np.array([7.5] * 10 + [2, 1, 0]) / 12
        self.stats = {"10": (1, 1.), "11": (1, 0.)}
        self.p = np.array([.4] * 10 + [.7, .2, .4])

    def test_quiz_and_ten_saves(self):
        for beta, state in (
            (0., {"answers": [("0", "1", "both")]}),
            (.5, {"acts": {str(i): ["open", "save"] for i in range(10)}}),
        ):
            s, j, t = .48 - .10 * beta, .22 + .15 * beta, .23 - .05 * beta
            with self.subTest(beta=beta, topics=True):
                learned, chosen = .30 + .40 * beta, .70 - .40 * beta
                topic = np.array([learned] * 10 + [chosen, learned, .35])
                actual = self.search.taste({**state, "topics": ["chosen"]}, self.stats)
                expected = s * self.s + j * self.j + t * topic + .07 * self.p
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_no_topics_transfers_topic_weight_to_semantics(self):
        for item in self.search.items[:10]:
            item[1] = []
        for beta, state in (
            (0., {"answers": [("0", "1", "both")]}),
            (.5, {"acts": {str(i): ["save"] for i in range(10)}}),
        ):
            with self.subTest(beta=beta):
                actual = self.search.taste(state, self.stats)
                expected = (.71 - .15 * beta) * self.s + (.22 + .15 * beta) * self.j + .07 * self.p
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_topics_only_and_empty_profile(self):
        topic = np.array([0.] * 10 + [1., 0., .35])
        actual = self.search.taste({"topics": ["chosen"]}, self.stats)
        np.testing.assert_allclose(actual, .93 * topic + .07 * self.p, atol=1e-12, rtol=0)
        self.assertIsNone(self.search.taste({}, self.stats))


if __name__ == "__main__":
    unittest.main()
