"""Small synthetic fixtures for reviewed visual groups. No user images required."""

import unittest
from unittest.mock import patch

import numpy as np

from experiments.quality import meme_clusters as groups
from experiments.quality import meme_labels as labels
from experiments.quality.meme_vocab import EMOTIONS, EXAMPLES, REVIEWED, TOPICS


class ClusterLabels(unittest.TestCase):
    def test_partition_and_review_binding(self):
        points = np.array([[1.0, 0.0], [1.0, 0.01], [0.0, 1.0], [0.01, 1.0]])
        clusters = groups.groups(points, count=2)
        self.assertEqual(
            {frozenset(group) for group in clusters},
            {frozenset([0, 1]), frozenset([2, 3])},
        )
        rows = [{"sha256": str(i)} for i in range(len(points))]
        stamp = groups.fingerprint(rows, clusters)
        self.assertNotEqual(stamp, groups.fingerprint(rows[::-1], clusters))
        with patch.object(
            groups, "read", return_value={"groups": clusters, "fingerprint": stamp}
        ):
            self.assertEqual(groups.checked(rows), clusters)
            with self.assertRaises(ValueError):
                groups.checked(rows[::-1])
        with self.assertRaisesRegex(ValueError, "Review clusters"):
            labels.subjects(rows, clusters, points)

    def test_no_self_vote_or_other_group(self):
        x = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        votes = labels.local_support(x, [[0, 1, 2], [3]], np.array([2, 2, 1, 1]))
        np.testing.assert_array_equal(votes, [0.5, 0.5, 0, 0])

    def test_group_and_exemplar_vocabulary(self):
        self.assertEqual(set(REVIEWED), set(TOPICS))
        self.assertEqual(set(EXAMPLES), set(EMOTIONS))
        for selected in EXAMPLES.values():
            self.assertEqual(len(selected), len(set(selected)))
            self.assertTrue(all(0 <= i < 16 for i in selected))

    def test_text_evidence_and_negation(self):
        self.assertEqual(labels.lexical(None), ([], []))
        self.assertEqual(labels.lexical("Который день не грустно"), ([], []))
        self.assertEqual(labels.lexical("Мой КОТ и собака"), (["Коты", "Собаки"], []))
        self.assertEqual(labels.lexical("Я НЕ выспался"), (["Сон"], ["Усталость"]))
        self.assertEqual(
            labels.lexical("Не понимаю геометрию"), (["Математика"], ["Недоумение"])
        )
        self.assertEqual(labels.lexical("not happy"), ([], []))
