import unittest

import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.fusion import HybridIndex, features, refine, standard


class FusionTests(unittest.TestCase):
    def test_api_default(self):
        class Stub:
            def search(self, q, mode, k):
                return [str(i) for i in range(k)]

            def details(self, key, mode):
                return {"id": key, "mode": mode}

        before = getattr(app.state, "search", None)
        try:
            app.state.search = Stub()
            client = TestClient(app)
            r = client.get("/api/search", params={"q": "пример"}).json()
            self.assertEqual([x["id"] for x in r["items"]], ["0", "1", "2", "3"])
            self.assertTrue(all(x["mode"] == "auto" for x in r["items"]))
            data = client.get(
                "/api/search", params={"q": "пример", "mode": "candidates", "k": 100}
            ).json()
            self.assertEqual(len(data["items"]), 100)
            self.assertEqual(
                client.get("/api/search", params={"q": "пример", "k": 101}).status_code,
                422,
            )
        finally:
            app.state.search = before

    def test_missing_ocr(self):
        data = {"nf_ocr": np.array([0.5, -np.inf]), "nf_desc": np.array([1.0, 0.75])}
        np.testing.assert_allclose(features(data, "nf40"), [0.8, 0.75])
        np.testing.assert_allclose(standard(np.array([1.0, 1.0])), [0.0, 0.0])

    def test_prefix(self):
        scores = np.array([4.0, 3.0, 2.0, 1.0])
        logits = np.array([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(refine(scores, logits, 4, 1, True), [0, 3, 2, 1])
        np.testing.assert_array_equal(refine(scores, logits, 4, 1, False), [3, 2, 1, 0])

    def test_id_alignment_and_reranker(self):
        spec = {
            "candidate_count": 100,
            "pool": {"method": "z", "weights": {"image": 1}},
            "rank": {"method": "z", "weights": {"nf_desc": 1}},
            "keep_first": True,
            "depth": 20,
            "batch_size": 4,
            "alpha": 1,
        }
        ids = list(range(120))
        mat = np.arange(120, dtype=np.float32)[:, None]
        index = HybridIndex(
            spec, ids, {"image": (ids[::-1], mat[::-1]), "nf_desc": (ids, -mat)}
        )
        keys, scores = index.retrieve(np.ones(1), np.ones(1))
        self.assertEqual(keys, ids[20:])

        class Edge:
            def score(self, q, items, records):
                return np.array(items)

        ordered = index.rerank("q", keys, scores, Edge(), {})
        self.assertEqual(ordered[:4], [20, 39, 38, 37])
        self.assertEqual(ordered[20:], keys[20:])
        self.assertEqual(set(ordered), set(keys))
