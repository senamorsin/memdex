"""Small public catalogues exercise paired replay without a server or model files."""

import csv
import json
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import personalization as experiment
from experiments.personalization_metrics import (
    aggregate,
    bootstrap,
    relevance,
    temporal_split,
)
from src.personal_metrics import changes, coverage
from src.personalization import Personalizer


def model(size=240):
    ids = [f"k{i}" for i in range(size)]
    items = {
        key: {"topics": [f"t{i % 2}"], "templates": [f"f{i // 2}"] if i < 8 else []}
        for i, key in enumerate(ids)
    }
    matrix = np.random.default_rng(42).normal(size=(size, 8)).astype(np.float32)
    return Personalizer(ids, matrix, items, {"retired": "k0"})


def case():
    return {
        "query_id": "id",
        "text": "привет",
        "mode": "auto",
        "type": "meaning",
        "pinned": True,
        "candidates": [f"k{i}" for i in range(24)],
        "judgments": {"k4": 2},
    }


class Metrics(unittest.TestCase):
    def test_incomplete_labels_never_become_zero(self):
        partial = relevance(["a", "b"], {"a": 2})
        self.assertIsNone(partial["ndcg10"])
        self.assertIsNone(partial["hit10"])
        self.assertEqual(partial["known_hit10"], 1)
        self.assertEqual(partial["judged_fraction"], 0.5)
        self.assertIsNone(relevance([], {})["mrr10"])
        missing = relevance([], {"x": 2})
        self.assertEqual(missing["ndcg10"], 0)
        self.assertEqual(missing["mrr10"], 0)
        zero = relevance(["a"], {"a": 0})
        self.assertIsNone(zero["ndcg10"])
        self.assertEqual(zero["zero_ideal"], 1)

    def test_graded_pairs_share_the_ideal(self):
        graded = relevance(["b", "a"], {"a": 2, "b": 1, "c": 2})
        self.assertEqual(
            (graded["hit1"], graded["hit10"], graded["mrr10"]), (0, 1, 0.5)
        )
        self.assertAlmostEqual(
            graded["ndcg10"], (1 + 3 / math.log2(3)) / (3 + 3 / math.log2(3) + 0.5)
        )
        self.assertEqual(changes(["a", "b"], ["b", "a"])["rank_shift20"], 1)
        self.assertIsNone(changes(["a"], ["a"])["overlap10"])
        self.assertEqual(changes(list(range(10)), list(range(1, 11)))["overlap10"], 0.9)

    def test_diversity_repeat_and_novelty(self):
        m = model(10)
        values = coverage(m, m.ids, {"k0", "k1"})
        v = m._units(m.ids)
        expected = np.mean([(1 - v[i] @ v[j]) / 2 for i in range(10) for j in range(i)])
        self.assertAlmostEqual(values["diversity10"], expected, places=6)
        self.assertEqual(values["template_coverage10"], 0.8)
        self.assertEqual(values["repeat10"], 0.5)
        self.assertEqual(values["saved_leak10"], 0.2)
        self.assertIsNone(values["novelty10"])
        short = coverage(m, m.ids[:5], set(), {"k0"})
        self.assertEqual(short["novelty10"], 0.8)
        self.assertIsNone(short["diversity10"])
        self.assertIsNone(coverage(m, [], set())["repeat10"])

    def test_equal_weight_for_queries_and_paired_intervals(self):
        rows = [
            {
                "query": qid,
                "type": "visual",
                "size": 10,
                "kind": "single",
                "variant": "C",
                "reference": "A",
                "metrics": {"hit10": score},
                "control": {"hit10": 0},
            }
            for qid, score in (("x", 1), ("x", 1), ("y", 0), ("z", None))
        ]
        summary = aggregate(rows, seed=5, samples=200)
        total = next(row for row in summary if row["group"] == "all")
        self.assertEqual((total["delta"], total["units"], total["pairs"]), (0.5, 2, 3))
        self.assertEqual((total["delta_lo95"], total["delta_hi95"]), (0.0, 1.0))
        self.assertIsNone(total["relative_delta"])
        self.assertEqual(bootstrap([0.3], 200, 5), (None, None))
        with self.assertRaises(ValueError):
            aggregate(rows + [rows[0]], seed=5, samples=0)


class Replay(unittest.TestCase):
    def test_latest_twenty_percent_hidden_but_still_available(self):
        m = model()
        self.assertIsNone(temporal_split(m, m.ids[:9] + ["retired", "unknown"]))
        known, held = temporal_split(m, ["retired", "unknown", *m.ids[:11]])
        self.assertEqual(known, m.ids[3:11])
        self.assertEqual(held, {"k0", "k1", "k2"})
        self.assertEqual(m.profile(known).excluded, set(known))
        for _, base, ids in experiment.feed_variants(
            m, known, experiment.random.Random(3)
        ):
            self.assertFalse(set(known).intersection(ids + base))

    def test_exact_discovery_exclusions_and_category_baseline(self):
        m = model()
        profile = m.profile([*m.ids[30:230], "k3"])
        q = case()
        observations = list(experiment.variants(m, q, profile))
        arms = {arm: (base, ids) for arm, _, base, ids in observations}
        self.assertEqual(arms["D"][0], arms["C"][1])
        self.assertEqual(arms["E1.0"][1], arms["E0.8"][0])
        self.assertNotIn("k3", arms["E0.7"][1])
        for mode, text in (("auto", "«цитата»"), ("rrf", "цитата")):
            protected = list(
                experiment.variants(m, {**q, "mode": mode, "text": text}, profile)
            )
            self.assertEqual(len(protected), 4)
            self.assertTrue(all(ids == q["candidates"] for _, _, _, ids in protected))

    def test_replay_is_stable_and_rejects_stale_or_partial_pools(self):
        m = model()
        profiles = list(experiment.synthetic(m, 54, 23))
        self.assertEqual(profiles, list(experiment.synthetic(m, 54, 23)))
        self.assertEqual({len(saved) for _, saved in profiles}, set(experiment.SIZES))
        self.assertEqual({kind for kind, _ in profiles}, set(experiment.KINDS))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                experiment, "catalogue", return_value=(m, {"active": len(m.items)})
            ),
            patch.object(experiment, "controls", side_effect=lambda *_: ([case()], {})),
            patch("builtins.print"),
        ):
            root = Path(folder)
            args = Namespace(
                out=root,
                scope="validation",
                split="dev",
                limit=1,
                seed=8,
                profiles=5,
                bootstrap=100,
                grades=None,
            )
            experiment.replay(args)
            first = json.loads((root / "manifest.json").read_text())
            experiment.replay(args)
            self.assertEqual(first, json.loads((root / "manifest.json").read_text()))
            with (root / "blind_pool.csv").open() as f:
                labels = list(csv.DictReader(f))
            self.assertTrue(labels)
            self.assertNotIn("variant", labels[0])
            self.assertEqual(len(labels), len({item["id"] for item in labels}))
            for label in labels:
                label["grade"] = 2 if label["id"] == "k2" else 0
            args.grades = root / "reviewed.csv"
            experiment.write_csv(args.grades, labels[1:])
            with self.assertRaises(ValueError):
                experiment.replay(args)
            self.assertEqual(
                experiment.file_digest(root / "pairs.csv"),
                first["csv_sha256"]["pairs.csv"],
            )
            experiment.write_csv(args.grades, labels)
            experiment.replay(args)
            self.assertIn("ndcg10", (root / "summary.csv").read_text())
            args.seed = 1234
            with self.assertRaises(ValueError):
                experiment.replay(args)
