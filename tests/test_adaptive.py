"""Public search behaviour under model contention, without GPU dependencies."""

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src import api
from src.adaptive import AdaptiveSearch
from src.facets import Catalogue


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        engine = self.engine = object.__new__(api.Search)
        engine.records = {
            "a": {"id": "a", "ocr_raw": "рыжий кот", "caption": "Парк"},
            "b": {"id": "b", "ocr_raw": "парк", "caption": "рыжий кот"},
            "c": {"id": "c", "ocr_raw": "каникулы", "caption": "Зима"},
            "held": {"id": "held", "ocr_raw": "кот", "caption": "рыжий кот"},
        }
        engine.catalogue = Catalogue(None, ["a", "b", "c"])
        engine.catalogue.items["c"] = {"topics": ["Учёба"]}
        engine.catalogue.groups["emotion", "Веселье"] = ["b"]
        engine.visual = {"mistral": True}
        engine.search = Mock(return_value=["c"])
        self.adaptive = AdaptiveSearch(engine, 500)
        self.addCleanup(self.adaptive.close)

    def lookup(self, q="кот", mode="auto", k=2, emotion=None):
        return self.adaptive.search(q, mode, k, emotion, time.perf_counter())

    def test_idle_uses_model_and_busy_uses_public_index(self):
        started = threading.Event()
        release = threading.Event()

        def wait(*args):
            started.set()
            release.wait(2)
            return ["c"]

        self.engine.search.side_effect = wait
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.lookup)
            self.assertTrue(started.wait(1))
            try:
                self.assertEqual(self.lookup(mode="rrf", k=1), (["a"], True))
                self.assertEqual(self.lookup(mode="mistral"), (["b", "a"], True))
                self.assertEqual(self.lookup(emotion="Веселье"), (["b"], True))
                self.assertEqual(self.lookup(emotion="нет"), ([], True))
                self.assertEqual(self.lookup("учеба"), (["c"], True))
                self.assertEqual(self.lookup("xyz"), ([], True))
                self.engine.catalogue.exclude(["b"])
                self.assertEqual(self.lookup(), (["a"], True))
            finally:
                release.set()
            self.assertEqual(first.result(), (["c"], False))
        self.engine.search.assert_called_once()

    def test_timeout_does_not_accumulate_stale_work(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.engine.search.side_effect = lambda *args: release.wait(2)
        self.adaptive.budget = 0.02
        for _ in range(12):
            self.assertTrue(self.lookup()[1])
        self.engine.search.assert_called_once()
        release.set()

    def test_slow_rerank_preserves_dense_candidates(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.engine.hybrid = object()
        self.adaptive.budget = 0.1

        def delayed(q, rerank, allowed, shortlist):
            shortlist.set_result(("held", "c", "a"))
            release.wait(2)
            return ["a", "c"]

        self.engine.search_fusion = delayed
        self.assertEqual(self.lookup(k=1), (["c"], True))
        self.assertEqual(self.lookup(mode="rrf", k=1), (["a"], True))
        release.set()

    def test_expired_request_and_explicit_benchmark(self):
        result = self.adaptive.search("рыжий", "auto", 1, None, time.perf_counter() - 3)
        self.assertTrue(result[1])
        self.engine.search.assert_not_called()
        self.assertEqual(self.lookup(mode="base"), (["c"], False))

    def test_cached_json_preserves_metadata_and_visibility(self):
        engine = self.engine
        engine.meta = {"scope": "validation"}
        engine.hybrid = None
        engine.records["c"]["caption"] = 'Привет "мир" 🌏' * 100
        index = Mock(sizes={key: (100, 200) for key in engine.catalogue.items})
        with patch.object(api.ImageIndex, "load", return_value=index):
            engine.prepare_search()
        self.addCleanup(engine.adaptive.close)
        self.enterContext(patch.object(api.app.state, "search", engine, create=True))
        client = TestClient(api.app)
        self.addCleanup(client.close)
        path = "/api/search?q=cat"
        res = client.get(path)
        self.assertEqual(res.headers["content-encoding"], "gzip")
        self.assertEqual(res.json()["items"], [engine.details("c")])
        self.assertFalse(res.json()["fallback"])
        grid = client.get(path + "&grid=1", headers={"Accept-Encoding": "gzip;q=0"})
        self.assertNotIn("content-encoding", grid.headers)
        (row,) = grid.json()["items"]
        self.assertEqual(row["caption"], engine.records["c"]["caption"])
        self.assertNotIn("image", row)
        engine.catalogue.exclude(["c"])
        self.assertEqual(client.get(path).json()["items"], [])
