"""Synthetic cascade and checkpoint tests. No models, sample files, or labels needed."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.quality import strict1500_big as big


def prediction(i, probability):
    return {
        "sha256": str(i),
        "scores": dict.fromkeys(big.jev.QUESTIONS, 0) | {"adult": probability},
        "seconds": 1.0,
        "config": "fixture",
    }


class SecondPassTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{"sha256": str(i)} for i in range(3)]
        self.flags = [dict(row, signals=[]) for row in self.rows]
        self.flags[0]["signals"] = ["similar"]
        self.first = [prediction(0, 0), prediction(1, 0.30), prediction(2, 0.2999)]

    def test_strict_cutoff_and_similar_copy(self):
        subset = big.select(self.rows, self.flags, self.first, "fixture")
        self.assertEqual(subset, self.rows[2:])

    def test_bad_predictions_are_rejected_even_for_blocked_rows(self):
        with self.assertRaises(ValueError):
            big.select(self.rows, self.flags, self.first[::-1], "fixture")
        self.first[0]["scores"].pop("politics")
        with self.assertRaises(ValueError):
            big.select(self.rows, self.flags, self.first, "fixture")

    def test_checkpoint_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "jev-4b.tmp"
            complete = json.dumps(self.first[0]) + "\n"
            tmp.write_text(complete + '{"partial":')
            self.assertEqual(big.resume(tmp, self.rows, "fixture"), [1.0])
            self.assertEqual(tmp.read_text(), complete)
            with self.assertRaises(ValueError):
                big.resume(tmp, self.rows, "new_configuration")

    def test_no_candidates_means_no_server(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(big, "WORK", Path(d)),
            patch.object(big, "REPORT", Path(d)),
            patch.object(big, "local_server") as server,
        ):
            big.run([], "input", "small", "rules")
            big.run([], "input", "small", "rules")
            server.assert_not_called()
            self.assertEqual((Path(d) / "jev-4b.jsonl").read_bytes(), b"")
