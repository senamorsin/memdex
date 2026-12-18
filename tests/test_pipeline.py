import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.build_validation import read_gold
from src.evaluate import grades_metrics
from src.normalize import normalize, tokenize
from src.retrieval import Lexical, join_matrix, rrf


class Pipeline(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  Ёж   １２\n АААА😅!"), "еж 12 аааа😅!")
        self.assertEqual(
            tokenize("Коты 🧑‍💻 １２ агафыва", "lemma"), ["кот", "🧑‍💻", "12", "агафыва"]
        )
        self.assertEqual(tokenize("ЖдЁшь?", "raw"), ["ЖдЁшь", "?"])

    def test_missing(self):
        metrics = grades_metrics(["unknown", "a", "b"], {"a": 0, "b": 1, "c": 2}, "c")
        self.assertAlmostEqual(metrics["mrr10"], 0.5)
        self.assertAlmostEqual(metrics["recall10"], 0.5)
        self.assertEqual(metrics["target10"], 0)
        self.assertEqual(rrf([["a", "b"], ["b", "c"]])[0], "b")
        self.assertFalse(Lexical([("a", "еж")], "norm").search("верблюд"))

    def test_mix(self):
        ids, mat = join_matrix(
            (["a"], np.array([[0.0, 1.0]])), (["b", "a"], np.array([[2.0, 3.0], [4.0, 5.0]])), 0.5
        )
        self.assertEqual(ids, ["b", "a"])
        np.testing.assert_array_equal(mat, [[2, 3], [2, 3]])

    def test_review(self):
        gold = read_gold()
        self.assertEqual(len(gold), 100)
        self.assertEqual(sum(not x[0] for x in gold.values()), 15)
        self.assertEqual(len({q for v in gold.values() for q in v[3:]}), 400)

    @unittest.skipUnless(Path("data/qrels.parquet").exists(), "needs local data")
    def test_dataset(self):
        q = pq.read_table("data/queries.parquet").to_pylist()
        self.assertEqual(sum(x["split"] == "test" for x in q), 160)
        self.assertEqual(len({(x["target_meme_id"], x["split"]) for x in q}), 100)
        self.assertEqual(pq.read_table("data/qrels.parquet").num_rows, 40000)
        rows = pq.read_table("data/memes.parquet").to_pylist()
        self.assertEqual(len({r["sha256"] for r in rows}), 100)
        for r in rows:
            if "ocr_embedding" in r and r.get("ocr_embedding") is not None:
                self.assertEqual(len(r["ocr_embedding"]), 1024)
                self.assertTrue(r["ocr_raw"].strip())
                self.assertAlmostEqual(np.linalg.norm(r["ocr_embedding"]), 1, places=5)
