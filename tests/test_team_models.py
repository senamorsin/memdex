"""Model comparison on synthetic votes and features only."""

import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality import team_models as tm


def vote(person, key, label):
    return {"person": person, "id": key, "funny": label}


def features(ids):
    y = np.array([int(key) % 2 for key in ids])
    text = np.where(y, "funny", "plain")
    return sparse.csr_matrix(np.eye(2)[y]), text, text


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class TeamModels(unittest.TestCase):
    def setUp(self):
        self.groups = {str(i): str(i) for i in range(10)}
        self.groups["copy"] = "0"
        self.features = self.enterContext(
            patch.object(tm, "_features", side_effect=features)
        )
        self.fixed = self.enterContext(
            patch.object(tm, "_fixed", return_value=(None, "missing"))
        )

    def test_duplicates_conflicts_and_group_weight(self):
        votes = [vote(p, "0", 0) for p in range(1, 6)]
        votes.extend([vote(1, "copy", 0), vote(2, "copy", 1), vote(1, "1", 1)])
        result = tm.evaluate(votes, self.groups)
        self.assertEqual(
            (result["n"], result["groups"], result["conflicts"]), (5, 2, 1)
        )
        self.assertEqual(result["rate"], 0.5)
        self.assertEqual(result["models"]["constant"]["ap"], 0.5)
        self.assertNotIn("v2", result["models"])
        self.assertEqual(result, tm.evaluate(votes[::-1], self.groups))
        self.features.assert_called_with(["0", "1"])
        json.dumps(result, allow_nan=False)

    def test_group_disjoint_folds_and_fixed_comparison(self):
        votes = [vote(p, str(i), i % 2) for i in range(10) for p in (1, 2)]
        self.fixed.return_value = (np.array([-1, 1] * 5), "ok")
        result = tm.evaluate(votes, self.groups)
        self.assertEqual(result["folds"], 5)
        self.assertEqual(result["changed_ocr"], 0)
        self.assertEqual(result["models"]["combined"], result["models"]["combined_raw"])
        self.assertEqual(set(result["models"]), {*tm.LEARNED, "constant", "v2"})
        for name in (*tm.LEARNED, "v2"):
            for metric in ("auc", "ap", "balanced_accuracy"):
                self.assertAlmostEqual(result["models"][name][metric], 1)
        self.assertEqual(result["models"]["constant"]["auc"], 0.5)
        json.dumps(result, allow_nan=False)

    def test_empty_and_degenerate(self):
        for votes in ([], [vote(1, "1", 0)], [vote(1, "copy", 1), vote(1, "0", 0)]):
            self.assertEqual(tm.evaluate(votes, self.groups)["models"], {})
        self.features.assert_not_called()
        result = tm.evaluate([vote(1, str(i), 1) for i in range(4)], self.groups)
        for row in result["models"].values():
            self.assertIsNone(row["auc"])
            self.assertIsNone(row["balanced_accuracy"])
        json.dumps(result, allow_nan=False)

    def test_unseen_terms_do_not_enter_vocabulary(self):
        text = np.array(["abc", "xyz", ""])
        self.assertEqual(tm._tfidf(text, [0])[1].nnz, 0)
        self.assertEqual(tm._tfidf(text, [2]).nnz, 0)


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class TeamModelInputs(unittest.TestCase):
    def test_v2_requires_complete_scores_and_no_training_alias(self):
        import pyarrow as pa

        rows = pa.table({"sha256": ["b", "a"], "funny": [0.2, -0.5]})
        groups = {"a": "a", "b": "b", "c": "c", "copy": "a"}
        with (
            patch.object(tm, "V2") as folder,
            patch.object(tm, "verified_summary"),
            patch.object(tm, "read", return_value={"items": [{"id": "copy"}]}),
            patch.object(tm.pq, "read_table", return_value=rows),
        ):
            folder.__truediv__.return_value.is_file.return_value = True
            self.assertEqual(tm._fixed(["a", "b"], groups), (None, "overlap"))
            groups["copy"] = "copy"
            self.assertEqual(tm._fixed(["b", "c"], groups), (None, "incomplete"))
            scores, status = tm._fixed(["a", "b"], groups)
            self.assertEqual(status, "ok")
            np.testing.assert_allclose(scores, [-0.5, 0.2])

    def test_watermark_detection_uses_entire_unlabelled_index(self):
        import pyarrow as pa

        def block(text, h):
            return {"text": text, "polygon": [[0, 0], [1, 0], [1, h], [0, h]]}

        rows = pa.Table.from_pylist(
            [
                {
                    "id": str(i),
                    "sha256": str(i),
                    "ocr_raw": f"message {i} logo-test",
                    "ocr_blocks": [block(f"message {i}", 20), block("logo-test", 5)],
                }
                for i in range(6)
            ]
        )
        with (
            patch.object(tm.pq, "read_table", return_value=rows),
            patch.object(tm, "indexed", return_value=np.eye(2)) as indexed,
        ):
            _, raw, clean = tm._features(["5", "0"])
            indexed.assert_called_once_with("mistral_image", ["5", "0"])
            self.assertEqual(
                raw.tolist(), ["message 5 logo-test", "message 0 logo-test"]
            )
            self.assertEqual(clean.tolist(), ["message 5", "message 0"])
