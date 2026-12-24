"""Private search and comparison integration without loading an encoder or live data."""

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from src import accounts, api, personal_api
from src.facets import Catalogue

ENDPOINT = "/api/personalize"


class PersonalizationAPI(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "accounts.db"
        # Mirror an existing installation, with no favorite timestamps.
        with sqlite3.connect(path) as old:
            old.execute("""CREATE TABLE favorites (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                scope TEXT NOT NULL,
                meme TEXT NOT NULL,
                UNIQUE (user_id,scope,meme))""")
            old.execute(
                "INSERT INTO favorites(user_id,scope,meme) VALUES(1,'full','retired')"
            )
        old.close()
        self.store = accounts.Accounts(path)
        # Reopening an upgraded database is idempotent.
        accounts.Accounts(path)
        self.engine = engine = object.__new__(api.Search)
        engine.meta = {"scope": "full", "model": "offline"}
        engine.cpu = True
        engine.vec = {}
        engine.visual = {}
        engine.hybrid = engine.reranker = None
        self.ids = [f"i{i}" for i in range(25)]
        engine.catalogue = Catalogue(None, self.ids)
        engine.catalogue.aliases["retired"] = "i0"
        engine.catalogue.groups["emotion", "Весело"] = ["i0", "i11", "i15"]
        matrix = np.ones((26, 2), dtype=np.float32)
        matrix[0] = [1, 0]
        matrix[2] = [0, 1]
        matrix[1] = [1, 0]
        matrix[25] = [1, 0]
        engine.related = ([*self.ids, "hidden"], matrix)
        engine.personalizer = personal_api.index(engine)
        engine.adaptive = Mock()
        engine.adaptive.search.side_effect = lambda q, mode, k, emotion, arrived: (
            [key for key in self.ids if key in engine._eligible(emotion)][:k],
            True,
        )
        engine.details = lambda key, mode="auto": {"id": key, "image": "/image/" + key}
        self.log = Mock()
        self.progress = Mock()
        self.progress.list.return_value = []
        for name, value in (
            ("search", engine),
            ("accounts", self.store),
            ("search_log", self.log),
            ("achievements", self.progress),
        ):
            self.enterContext(patch.object(api.app.state, name, value, create=True))
        self.client = TestClient(api.app)
        self.client.headers["X-Memdex"] = "1"
        self.addCleanup(self.client.close)

    def send(self, compare=False, **body):
        response = self.client.post(
            ENDPOINT + ("/compare" if compare else ""), json=body
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("no-store", response.headers["cache-control"])
        return response.json()

    def signin(self):
        response = self.client.post(
            "/api/account/register",
            json={"username": "тест", "password": "просто для проверки"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["favorites"], ["i0"])
        self.client.headers["X-Memdex-User"] = str(response.json()["user"]["id"])

    def test_guest_feed_scoped_to_public_eligible_ids(self):
        self.assertTrue(self.client.get("/api/info").json()["personalization"])
        data = self.send(
            kind="feed",
            saved=["retired", "i0", "hidden", "unknown"],
            times={"i0": 100000},
            emotion="Весело",
            diversity=1,
        )
        self.assertEqual([x["id"] for x in data["items"]], ["i11", "i15"])
        self.assertEqual(
            data["personalization"], {"kind": "feed", "applied": True, "used": 1}
        )
        self.assertEqual(self.send(kind="feed", saved=[])["items"], [])
        self.assertEqual(
            self.send(kind="feed", saved=["i0"], emotion="неизвестно")["items"], []
        )
        self.engine.adaptive.search.assert_not_called()
        self.log.begin.assert_not_called()

    def test_control_and_variant_share_one_retrieval_and_exclusions(self):
        data = self.send(True, kind="discover", q="кот", saved=["retired", "i1"], k=10)
        self.assertTrue(data["fallback"])
        self.engine.adaptive.search.assert_called_once()
        self.assertEqual([c["id"] for c in data["control"]], self.ids[2:12])
        self.assertFalse({"i0", "i1"} & {c["id"] for c in data["variant"]})
        data = self.send(True, kind="discover", q="кот", diversity=1, saved=["retired"])
        self.assertEqual(data["control"], data["variant"])
        self.log.begin.assert_not_called()
        self.log.finish.assert_not_called()

    def test_quote_or_text_search_keeps_order_and_requested_k(self):
        for kind in ("personal", "discover"):
            for mode, q in [
                ("rrf", "кот"),
                ("auto", "«мем»"),
                ("bm25", "кот"),
                ("ocr", "кот"),
            ]:
                data = self.send(kind=kind, q=q, mode=mode, k=7, saved=self.ids[::-1])
                self.assertEqual([c["id"] for c in data["items"]], self.ids[:7])
                self.assertEqual(self.engine.adaptive.search.call_args.args[2], 7)
                self.assertFalse(data["personalization"]["applied"])

    def test_guest_weight_limits_no_identifier_echo_and_origin_required(self):
        for invalid in (
            {"weight": 0.11},
            {"weight": -1},
            {"weight": True},
            {"saved": ["x" * 129]},
            {"diversity": 1.1},
            {"times": {"secret": -1}},
            {"q": "  "},
            {"k": 101},
            {"centers": 6},
            {"saved": ["x"] * 50001},
        ):
            body = {"kind": "personal", "q": "кот", "saved": ["secret"], **invalid}
            r = self.client.post(ENDPOINT, json=body)
            self.assertEqual(r.status_code, 422, r.text[:200])
            self.assertNotIn("secret", r.text)
            self.assertIn("no-store", r.headers["cache-control"])
        for headers in ({"Origin": "http://elsewhere"}, {"X-Memdex": "0"}):
            self.assertEqual(
                self.client.post(
                    ENDPOINT, json={"kind": "feed"}, headers=headers
                ).status_code,
                403,
            )
        self.assertEqual(
            self.client.post(
                ENDPOINT, json={"kind": "feed"}, headers={"X-Memdex-User": "1"}
            ).status_code,
            409,
        )
        self.log.begin.assert_not_called()
        self.engine.adaptive.search.assert_not_called()

    def test_server_account_saves_migration_and_guest_isolation(self):
        self.signin()
        # The client cannot change the active account's profile via the request body.
        body = {"kind": "feed", "saved": ["i1", "i2"], "diversity": 1}
        self.assertEqual(self.send(**body)["items"][0]["id"], "i1")
        self.client.put("/api/account/favorites/i1")
        self.client.post("/api/account/import", json={"ids": ["i2"]})
        with self.store.connection() as db:
            times = dict(db.execute("SELECT meme,saved_at FROM favorites"))
        self.assertIsNone(times["retired"])
        self.assertIsNone(times["i2"])
        self.assertGreater(times["i1"], 0)
        data = self.send(True, **body)
        self.assertEqual(data["personalization"]["used"], 3)
        for key in ("control", "variant"):
            self.assertFalse({"i0", "i1", "i2"} & {item["id"] for item in data[key]})
        del self.client.headers["X-Memdex-User"]
        self.assertEqual(self.client.post(ENDPOINT, json=body).status_code, 409)

    def test_cached_grid_achievements_and_comparison_isolation(self):
        self.signin()
        self.engine.grid = {
            key: api.encode_card({"id": key, "caption": "мем " * 50})
            for key in self.ids
        }
        body = {
            "kind": "personal",
            "q": "кот",
            "grid": True,
            "origin": "typed",
            "k": 10,
        }
        data = self.send(**body)
        self.assertEqual(len(data["items"]), 10)
        self.assertNotIn("image", data["items"][0])
        self.assertEqual(data["achievements"], [])
        self.progress.search.assert_called_once()
        compare = self.send(True, **body)
        self.assertEqual(compare["variant"], data["items"])
        self.progress.search.assert_called_once()
        self.log.begin.assert_not_called()

    def test_unavailable_index_uses_safe_fallback(self):
        self.engine.personalizer = None
        self.assertFalse(self.client.get("/api/info").json()["personalization"])
        for kind, first in [("personal", "i0"), ("discover", "i1")]:
            data = self.send(kind=kind, q="кот", saved=["retired"])
            self.assertEqual(data["items"][0]["id"], first)
            self.assertFalse(data["personalization"]["applied"])
        self.assertEqual(self.send(kind="feed", saved=["i1"])["items"], [])

    def study(self):
        from src.personal_study import Store

        store = Store(self.store.path.with_name("study.sqlite3"))
        self.enterContext(
            patch.object(api.app.state, "personal_study", store, create=True)
        )
        self.client.headers["X-Memdex-Participant"] = "e" * 32
        return store

    def test_blind_vote_stays_bound_to_the_same_anonymous_pair(self):
        store = self.study()
        endpoint = "/api/personal-study/"
        query = {"kind": "discover", "q": "secret query", "saved": ["retired"]}

        def pair():
            reply = self.client.post(endpoint + "pair", json=query)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertIn("no-store", reply.headers["Cache-Control"])
            return reply.json()

        first = pair()
        self.engine.adaptive.search.assert_called_once()
        self.log.begin.assert_not_called()
        self.assertTrue(first["fallback"])
        self.assertFalse(first["voted"])
        self.assertIsNone(first["result"])
        self.assertNotIn("variant", first)
        for side in ["left", "right"]:
            self.assertEqual(len(first[side]), 10)
            for card in first[side]:
                self.assertEqual(list(card), ["id"])
                self.assertNotEqual(card["id"], "i0")
        self.assertEqual(pair(), first)
        vote = {"pair": first["pair"], "choice": "tie", "diversity": "right"}
        self.client.headers["X-Memdex-Participant"] = "a" * 32
        self.assertEqual(
            self.client.post(endpoint + "vote", json=vote).status_code, 404
        )
        self.client.headers["X-Memdex-Participant"] = "e" * 32
        decision = self.client.post(endpoint + "vote", json=vote).json()
        self.assertEqual(decision["choice"], "tie")
        self.assertIn(decision["variant"], ("left", "right"))
        self.assertIsNotNone(decision["metrics"]["overlap"])
        self.assertIsNotNone(decision["metrics"]["control"]["diversity"])
        self.assertEqual(
            self.client.post(
                endpoint + "vote", json={**vote, "choice": "right"}
            ).json(),
            decision,
        )
        self.assertEqual(pair()["result"], decision)
        with store.connection() as db:
            report = list(db.iterdump())
        self.assertNotIn("secret query", str(report))
        self.assertNotIn("retired", str(report))
        self.assertNotIn("e" * 32, str(report))
        if os.name != "nt":  # Windows permissions use ACLs, not POSIX mode bits.
            self.assertEqual(store.path.stat().st_mode & 0o777, 0o600)

    def test_exposures_and_saves_are_idempotent_private_and_ranked(self):
        store = self.study()
        endpoint = "/api/personal-study/event"
        exposure = {
            "type": "exposure",
            "exposure": "c" * 32,
            "session": "d" * 32,
            "variant": "normal",
            "items": ["i1", "i2"],
            "offset": 12,
            "elapsed": 45.4,
            "ms": 5.1,
            "fallback": True,
            "cached": False,
            "error": False,
            "reformulation": True,
        }
        save = {"type": "save", "exposure": "c" * 32, "item": "i2"}

        def post(data, code=200, **headers):
            r = self.client.post(endpoint, json=data, headers=headers)
            self.assertEqual(r.status_code, code, r.text)
            if code == 200:
                self.assertIn("no-store", r.headers["Cache-Control"])
            return r

        post(save, 422)
        post(exposure, 403, Origin="https://invalid.example")
        for change in (
            {"items": ["hidden"]},
            {"variant": "personal"},
            {"items": ["i1", "i1"]},
            {"elapsed": -1},
            {"query": "secret query"},
            {"saved": ["i1"]},
        ):
            self.assertNotIn("secret query", post({**exposure, **change}, 422).text)
        post(exposure)
        post({**exposure, "offset": 0})
        post({**save, "item": "i4"}, 422)
        post(save, 422, **{"X-Memdex-Participant": "a" * 32})
        post(save)
        post(save)
        post({**exposure, "items": [], "offset": 0, "exposure": "b" * 32})
        with store.connection() as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM exposures").fetchone()[0], 2
            )
            self.assertEqual(
                [r[0] for r in db.execute("SELECT position FROM saves")], [14]
            )

    def test_blind_comparison_pair_uses_account_identity_and_validates_tab(self):
        self.study()
        self.signin()
        path = "/api/personal-study/pair"
        pair = self.client.post(path, json={"kind": "feed", "saved": ["i1"]}).json()
        self.assertNotIn("i0", [row["id"] for row in pair["left"] + pair["right"]])
        del self.client.headers["X-Memdex-User"]
        self.assertEqual(self.client.post(path, json={"kind": "feed"}).status_code, 409)
        self.assertEqual(
            self.client.post(
                "/api/personal-study/vote", json={"pair": pair["pair"], "choice": "tie"}
            ).status_code,
            409,
        )

    def test_reversible_moderation_covers_aliases_feed_tags_favorites_and_previews(
        self,
    ):
        from src import catalogue_admin
        from src.catalogue_visibility import Visibility

        self.signin()
        engine = self.engine
        engine.visibility = Visibility(engine, self.progress)
        self.assertEqual(self.client.delete("/api/catalogue/i0").status_code, 403)
        catalogue_admin.set_role(self.store, True, uid=1)
        self.assertTrue(self.client.get("/api/account").json()["can_moderate"])
        key = "/api/catalogue/retired"
        self.assertEqual(self.client.delete(key).json(), {"ok": True, "id": "i0"})
        self.assertNotIn("i0", engine.catalogue.items)
        self.assertNotIn("i0", self.progress.catalogue.items)
        self.assertNotIn("i0", engine.catalogue.page("emotion", "Весело", 1, 12)[0])
        self.assertFalse(engine.catalogue.unique(["i0", "retired"]))
        self.assertFalse(self.client.get("/api/account").json()["favorites"])
        self.assertEqual(self.client.put("/api/account/favorites/i0").status_code, 404)
        self.assertFalse(engine.personalizer.profile(["retired", "i0"]).used)
        self.assertNotIn(
            "i0", engine.personalizer.feed(engine.personalizer.profile(["i1"]))
        )
        self.assertNotIn("i0", engine.personalizer.position)
        for card in ("retired", "i0"):
            for path in ("/image/", "/thumbnail/"):
                self.assertEqual(self.client.get(path + card).status_code, 404)
            self.assertRaises(api.HTTPException, api.Search.details, engine, card)
        self.assertEqual(catalogue_admin.hidden(self.store, "full"), {"i0"})
        self.assertEqual(self.client.put(key).status_code, 200)
        self.assertEqual(engine.catalogue.unique(["i0", "retired"]), ["i0"])
        self.assertEqual(self.client.get("/api/account").json()["favorites"], ["i0"])
        self.assertIn("i0", engine.personalizer.position)
        self.assertEqual(
            engine.catalogue.page("emotion", "Весело", 1, 12)[0], ["i0", "i11", "i15"]
        )
