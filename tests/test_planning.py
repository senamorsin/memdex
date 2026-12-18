import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.capacity_300 import fcfs
from experiments.quality_score import aggregate, score
from experiments.visual_clarification import followup, proposals


class PlanningTests(unittest.TestCase):
    def test_fifo(self):
        arrivals = np.array([0.0, 0.0, 1.0, 9.0])
        service = np.array([2.0, 1.0, 3.0, 1.0])
        np.testing.assert_array_equal(fcfs(arrivals, service), [2.0, 3.0, 5.0, 1.0])

    def test_unjudged(self):
        self.assertEqual(score(0, 0), (None, None, None))
        self.assertEqual(score(3, 6)[0], 50.0)
        self.assertLess(score(3, 3)[0], score(4, 4)[0])

    def test_counterbalanced_inputs(self):
        # Anonymous unit-test fixtures, unrelated to the corpus.
        config = {
            "version": "unit",
            "pairs": [{"id": "pair", "a": "one", "b": "two", "language": "ru"}],
        }
        with TemporaryDirectory() as folder:
            f = Path(folder) / "example.json"
            record = {"pair_id": "pair", "left": "two", "right": "one", "choice": "a"}

            def save(items):
                f.write_text(json.dumps({"version": "unit", "ratings": items}))

            save([record])
            rows = aggregate(config, [f])
            self.assertEqual([r["yes"] for r in rows], [0, 1])
            save([record, record])
            with self.assertRaises(ValueError):
                aggregate(config, [f])
            record["choice"] = "skip"
            save([record])
            self.assertTrue(all(r["quality"] is None for r in aggregate(config, [f])))

    def test_visual_options(self):
        similarity = np.eye(40)
        options = proposals(similarity)
        self.assertEqual(len(set(options)), 3)
        self.assertTrue(all(i < 12 for i in options))
        results = followup(similarity, options[0])
        self.assertEqual(len(set(results)), 12)
        self.assertTrue(all(12 <= i < 40 for i in results))
