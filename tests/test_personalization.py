import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src import api
from src.facets import Catalogue
from src.personalization import Preferences, item_rrf, ranks, reorder


class Personalization(unittest.TestCase):
    def setUp(self):
        self.ids = [str(i) for i in range(60)]
        self.saved = self.ids[25:]
        rows = np.tile([1., 0.], (60, 1))
        rows[0] = [-1., 0.]
        rows[2:20] = [0., 1.]
        catalog = Catalogue.__new__(Catalogue)
        catalog.items = dict.fromkeys(self.ids)
        catalog.aliases = {"alias": "25"}
        self.engine = SimpleNamespace(
            related=(self.ids, rows),
            related_index={k: i for i, k in enumerate(self.ids)},
            catalogue=catalog, hybrid=None,
            search=lambda q, mode, k: self.ids[:k],
            details=lambda key, mode: {"id": key},
            _eligible=lambda emotion: {"1", "4", "25"} if emotion else catalog.items,
        )

    def test_rank_and_pin(self):
        np.testing.assert_allclose(ranks([2, 2, 3]), [.25, .25, 1])
        prefs = Preferences(ids=self.saved)
        result = reorder(self.engine, self.ids, prefs, 60)
        self.assertEqual(result[0], "1")
        self.assertEqual(result[20:], self.ids[20:])
        self.engine.hybrid = SimpleNamespace(spec={"keep_first": True})
        self.assertEqual(reorder(self.engine, self.ids, prefs, 60)[0], "0")

    def test_fallback(self):
        for saved in ([], ["absent"], ["25", "alias"] * 50):
            self.assertEqual(reorder(self.engine, self.ids, Preferences(ids=saved), 60), self.ids)
        prefs = Preferences(ids=self.saved, weight=0)
        self.assertEqual(reorder(self.engine, self.ids, prefs, 60), self.ids)
        self.engine.related = None
        self.assertEqual(reorder(self.engine, self.ids, Preferences(ids=self.saved), 60), self.ids)

    def test_exclusions(self):
        prefs = Preferences(ids=["alias", "2"], variant="discover")
        result = reorder(self.engine, self.ids, prefs, 60)
        self.assertEqual(set(result), set(self.ids) - {"25", "2"})
        self.assertEqual(result[0], "0")
        prefs = Preferences(ids=["alias"], variant="feed")
        self.assertEqual(set(reorder(self.engine, [], prefs, 10, "happy")), {"1", "4"})

    def test_rrf_overlap_and_cutoff(self):
        keys = list(range(99))
        angles = np.linspace(0, np.pi / 2, len(keys))
        rows = np.column_stack((np.cos(angles), np.sin(angles)))
        scores = item_rrf(keys, rows, np.eye(2), set(keys), set())
        decay = 2 ** (-1 / 30)
        self.assertAlmostEqual(scores[49], (1 + decay) / 110)
        self.assertAlmostEqual(scores[0], 1 / 61)
        self.assertAlmostEqual(scores[98], decay / 61)
        self.assertEqual(max(scores, key=scores.get), 49)

    def test_opposite_seeds_and_limit(self):
        def feed(ids):
            return reorder(self.engine, [], Preferences(ids=ids, variant="feed"), 100)

        self.assertEqual(len(feed(["alias", "25"])), 50)
        self.assertEqual(feed(["25", "0"])[0], "1")
        # The sixth save is excluded but must not vote for its neighbours.
        self.assertEqual(feed(["alias", "25", "26", "27", "28", "29", "0"]),
                         ["1"] + self.ids[20:25] + self.ids[30:] + self.ids[2:16])

    def test_http(self):
        client = TestClient(api.app)
        with patch.object(api.app.state, "search", self.engine, create=True):
            response = client.post("/api/search?emotion=happy",
                                   json=dict(ids=["alias"], variant="feed"))
            self.assertEqual([x["id"] for x in response.json()["items"]], ["1", "4"])
            for q, mode in [("«кот»", "auto"), ("кот", "rrf"), ('"кот"', "desc")]:
                params = dict(q=q, mode=mode, k=25)
                baseline = client.get("/api/search", params=params).json()["items"]
                response = client.post("/api/search", params=params,
                                       json=dict(ids=self.saved, variant="discover"))
                self.assertEqual(response.json()["items"], baseline)
                self.assertIn("no-store", response.headers["cache-control"])
            for body in ({"ids": ["1"] * 201}, {"ids": [], "weight": .11}):
                self.assertEqual(client.post("/api/search?q=x", json=body).status_code, 422)
