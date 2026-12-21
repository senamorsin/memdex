"""Public discovery on synthetic records, vectors and local temporary files."""

import hashlib
import io
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from PIL import Image

from src import api, final_catalogue
from src.facets import Catalogue
from src.fusion import HybridIndex


class Discovery(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.labels = self.home / "labels.parquet"
        self.engine = engine = object.__new__(api.Search)
        engine.meta = {"scope": "full", "model": "demo"}
        engine.cpu = True
        engine.hybrid = engine.reranker = engine.related = None
        engine.visual = {}
        engine.vec = {}
        engine.lock = threading.RLock()
        self.ids = [f"m{i}" for i in range(150)]
        engine.catalogue = Catalogue(None, self.ids)
        engine.catalogue.items["m0"] = {
            "audience": ["Студенты"],
            "mood": ["Весело"],
            "templates": None,
        }
        engine.catalogue.groups["audience", "Студенты"] = ["m0"]
        engine.records = {k: {"id": k, "tags": None} for k in self.ids}
        engine.cleared = {k: hashlib.sha256(k.encode()).hexdigest() for k in self.ids}
        self.rows = [
            {
                "id": k,
                "sha256": engine.cleared[k],
                "topics": ["Учёба"] if i < 13 else [],
                "emotion": ["Восторг"] if i >= 147 else None,
            }
            for i, k in enumerate(self.ids)
        ]
        self.enterContext(patch.object(api.app.state, "search", engine, create=True))
        self.enterContext(patch.object(api.app.state, "search_log", None, create=True))
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def apply(self, rows):
        pq.write_table(pa.Table.from_pylist(rows), self.labels)
        self.engine.catalogue.add_labels(
            self.labels, self.engine.cleared, self.engine.records
        )

    def test_exact_join_and_tag_pages(self):
        self.engine.catalogue.add_labels(
            self.labels, self.engine.cleared, self.engine.records
        )
        self.assertIsNone(self.engine.catalogue.items["m1"])
        self.apply(self.rows[::-1])
        info = self.client.get("/api/info").json()
        self.assertIn(
            {"key": "emotion", "value": "Восторг", "count": 3}, info["tag_options"]
        )
        self.assertFalse(info["similar"])
        item = self.client.get("/api/meme/m0").json()
        self.assertEqual(
            item["tags"], ["Студенты", "Весело", "Учёба", "Без распознанного текста"]
        )
        self.assertEqual(item["facets"]["mood"], ["Весело"])
        self.assertEqual(item["facets"]["emotion"], [])
        for kind, value, page, total, expected in [
            ("topics", "Учёба", 2, 13, ["m0"]),
            ("emotion", "Восторг", 1, 3, ["m149", "m148", "m147"]),
            ("audience", "Студенты", 1, 1, ["m0"]),
        ]:
            reply = self.client.get(
                "/api/tag", params={"kind": kind, "value": value, "page": page}
            )
            self.assertIn("no-store", reply.headers["cache-control"])
            self.assertEqual(reply.json()["total"], total)
            self.assertEqual([x["id"] for x in reply.json()["items"]], expected)

    def test_format_uses_cleaned_words_and_confidence_is_independent(self):
        examples = [
            ("...! ✨", "Без распознанного текста"),
            ("Что-то раз, два, три, четыре!", "До 5 слов"),
            ("весело " * 6, "6–20 слов"),
            ("test " * 20, "6–20 слов"),
            ("ещё " * 21, "Больше 20 слов"),
        ]
        for i, (text, _) in enumerate(examples):
            self.engine.records[self.ids[i]]["ocr_raw"] = text
        for row, topic, emotion in zip(
            self.rows[:4], [0.2, 0.1, 0.2, 0.8], [0.1, 0.9, None, 0.5], strict=True
        ):
            row.update(
                topics=["Задачи"],
                emotion=["Азарт"],
                topics_score=topic,
                emotion_score=emotion,
            )
        self.apply(self.rows)
        for i, (_, form) in enumerate(examples):
            item = self.client.get("/api/meme/" + self.ids[i]).json()
            self.assertEqual(item["facets"]["format"], [form])
            self.assertNotIn(form, item["facets"]["topics"])
            self.assertNotIn("_score", str(item))
        for kind, value, order in [
            ("format", "6–20 слов", ["m2", "m3"]),
            ("topics", "Задачи", ["m3", "m0", "m2", "m1"]),
            ("emotion", "Азарт", ["m1", "m3", "m0", "m2"]),
        ]:
            response = self.client.get(
                "/api/tag", params={"kind": kind, "value": value}
            )
            self.assertEqual([r["id"] for r in response.json()["items"]], order)

    def test_invalid_labels_are_never_partially_applied(self):
        for rows in [
            self.rows[:-1],
            self.rows + [self.rows[0]],
            self.rows[:-1] + [dict(self.rows[-1], id="hidden")],
            self.rows[:-1] + [dict(self.rows[-1], sha256="stale")],
            self.rows[:-1] + [dict(self.rows[-1], topics=["", "Учёба"])],
            self.rows[:-1] + [dict(self.rows[-1], emotion=["x", "x"])],
            [dict(self.rows[0], emotion_score=float("nan")), *self.rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                self.apply(rows)
        self.assertNotIn(("topics", "Учёба"), self.engine.catalogue.groups)
        self.assertIsNone(self.engine.catalogue.items["m1"])

    def test_tag_and_emotion_filter_before_pagination(self):
        for i, row in enumerate(self.rows):
            row["topics"] = ["Коты"] if 1 <= i <= 28 else ["Другое"]
            row["topics_score"] = float(i)
            row["emotion"] = ["Грусть"] if i % 2 else []
        self.rows[1]["emotion"].append("Усталость")
        self.apply(self.rows)

        def options():
            return {
                (t["key"], t["value"]): t
                for t in self.client.get("/api/info").json()["tag_options"]
            }

        tags = options()
        self.assertNotIn("emotion_counts", tags["emotion", "Грусть"])
        self.assertEqual(tags["topics", "Коты"]["count"], 28)
        self.assertEqual(
            tags["topics", "Коты"]["emotion_counts"], {"Грусть": 14, "Усталость": 1}
        )
        self.assertEqual(tags["audience", "Студенты"]["emotion_counts"], {})
        self.assertEqual(
            tags["format", "Без распознанного текста"]["emotion_counts"],
            {"Грусть": 75, "Усталость": 1},
        )

        def page(number, emotion="Грусть"):
            result = self.client.get(
                "/api/tag",
                params={
                    "kind": "topics",
                    "value": "Коты",
                    "emotion": emotion,
                    "page": number,
                },
            ).json()
            return result["total"], [r["id"] for r in result["items"]]

        self.assertEqual(page(1), (14, [f"m{i}" for i in range(27, 4, -2)]))
        self.assertEqual(page(2), (14, ["m3", "m1"]))
        self.assertEqual(page(3), (14, []))
        self.assertEqual(page(1, "Усталость"), (1, ["m1"]))
        self.assertEqual(page(1, "Неизвестно"), (0, []))
        self.engine.catalogue.exclude(["m1"])
        self.assertEqual(page(2), (13, ["m3"]))
        self.assertEqual(options()["topics", "Коты"]["emotion_counts"], {"Грусть": 13})

    def test_filter_precedes_global_shortlists_and_reranker(self):
        self.apply(self.rows)
        engine = self.engine
        ids = self.ids
        matrix = np.arange(len(ids), 0, -1, dtype=np.float32)[:, None]
        engine.encode_query = lambda *args: np.ones(1, dtype=np.float32)
        engine.visual = {"mistral": ("mistral", ids, matrix, {"dimension": 1})}
        engine.lex = {"ocr": SimpleNamespace(ids=ids, search=lambda q, n: ids[:n])}
        engine.vec = {"ocr": (ids, matrix), "auto": (ids, matrix)}
        pool = {"method": "z", "weights": {"image": 1, "nf_desc": 1}}
        spec = {
            "candidate_count": 100,
            "pool": pool,
            "rank": pool,
            "depth": 20,
            "batch_size": 4,
            "keep_first": True,
            "alpha": 0.25,
        }
        engine.hybrid = HybridIndex(
            spec, ids, {"image": (ids[::-1], matrix[::-1]), "nf_desc": (ids, matrix)}
        )
        engine.reranker = Mock()
        engine.reranker.score.side_effect = lambda q, batch, records: np.zeros(
            len(batch)
        )
        expected = ids[-3:]
        for mode in ("auto", "mistral", "rrf", "ocr", "base", "bm25", "candidates"):
            reply = self.client.get(
                "/api/search",
                params={"q": "тест", "mode": mode, "emotion": "Восторг", "k": 100},
            )
            self.assertEqual([r["id"] for r in reply.json()["items"]], expected, mode)
        engine.reranker.score.assert_called_once_with("тест", expected, engine.records)
        self.assertEqual(engine.search("тест", "auto", 4, emotion="нет"), [])
        self.assertEqual(engine.search("тест", "auto", 3), ids[:3])

    def test_similar_omits_seed_alias_and_ineligible_hits(self):
        engine = self.engine
        engine.catalogue.aliases["old"] = "m0"
        engine.catalogue.exclude(["m1"])
        ids = ["old", "m1", "m0", "m3", "m2"]
        matrix = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0.8, 0.6]])
        engine.related = ids, matrix
        engine.related_index = {k: i for i, k in enumerate(ids)}
        self.assertTrue(self.client.get("/api/info").json()["similar"])
        for key in ["m0", "old"]:
            result = self.client.get("/api/similar", params={"id": key})
            self.assertIn("no-store", result.headers["cache-control"])
            self.assertEqual([x["id"] for x in result.json()["items"]], ["m2", "m3"])
        for key in ["m1", "unknown"]:
            self.assertEqual(self.client.get("/api/similar?id=" + key).status_code, 404)
        for k in [0, 101]:
            reply = self.client.get("/api/similar", params={"id": "m0", "k": k})
            self.assertEqual(reply.status_code, 422)
        self.assertEqual(
            len(self.client.get("/api/similar?id=m0&k=1").json()["items"]), 1
        )
        engine.catalogue.groups["emotion", "Тоска"] = ["m1", "m3"]
        response = self.client.get(
            "/api/similar", params={"id": "m0", "emotion": "Тоска", "k": 1}
        )
        self.assertEqual([x["id"] for x in response.json()["items"]], ["m3"])

    def test_preview_orientation_and_checks_even_after_cache_hit(self):
        path = self.home / "sample.jpg"
        exif = Image.Exif()
        exif[274] = 6
        exif[315] = "private metadata"
        Image.new("RGB", (800, 1600), "blue").save(path, exif=exif)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        self.engine.records["m0"]["image_path"] = path
        self.engine.cleared["m0"] = digest
        card = self.client.get("/api/meme/m0").json()
        self.assertEqual((card["width"], card["height"]), (1600, 800))
        link = card["thumbnail"]
        self.assertEqual(self.client.get(card["image"]).content, data)
        for query, size in [("", (384, 192)), ("?width=640", (640, 320))]:
            reply = self.client.get(link + query)
            self.assertEqual(reply.headers["content-type"], "image/webp")
            self.assertIn("no-store", reply.headers["cache-control"])
            with Image.open(io.BytesIO(reply.content)) as image:
                self.assertEqual(image.size, size)
                self.assertFalse(image.getexif())
        self.assertEqual(self.client.get(link + "?width=9999").status_code, 422)
        path.write_bytes(b"replaced")
        for url in (link, card["image"]):
            self.assertEqual(self.client.get(url).status_code, 404)
        path.write_bytes(data)
        self.engine.catalogue.exclude(["m0"])
        self.assertEqual(self.client.get(link).status_code, 404)

    def test_external_thumbnail_uses_release_path_checks(self):
        data = io.BytesIO()
        Image.new("RGB", (16, 16)).save(data, format="JPEG")
        raw = data.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        path = self.home / "memachh" / f"{digest}.jpg"
        path.parent.mkdir()
        path.write_bytes(raw)
        self.enterContext(patch.object(final_catalogue, "IMAGES", self.home))
        self.engine.final = SimpleNamespace(hashes={"m0": digest})
        self.engine.records["m0"]["image_path"] = path
        self.assertEqual(self.client.get("/thumbnail/m0").status_code, 200)
        wrong = self.home / "other.jpg"
        wrong.write_bytes(raw)
        self.engine.records["m0"]["image_path"] = wrong
        self.assertEqual(self.client.get("/thumbnail/m0").status_code, 404)
