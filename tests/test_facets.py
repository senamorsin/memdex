import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from src.api import Search, app
from src.facets import Catalogue
from src.moderation import classify


class ModerationTests(unittest.TestCase):
    def test_only_positive_evidence(self):
        clear = [0, 0, 1, 0, 0]
        for text in ("", "18 + 5 = 23", "2018+2", "учебник"):
            row = classify({"id": "a", "ocr_raw": text}, clear)
            self.assertIsNone(row["adult"])
        for text in ("18+", "только для взрослых", "🔞"):
            row = classify({"id": "a", "ocr_raw": text}, clear)
            self.assertTrue(row["adult"])
            self.assertIsNone(row["review"])
        row = classify({"id": "a"}, [0, 0, 0, 0.99, 0.01])
        self.assertEqual(row["review"], ["visual"])
        self.assertIsNone(row["adult"])

    def test_gallery_and_visibility(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tags.parquet"
            rows = [
                {
                    "id": str(i),
                    "audience": ["Студенты"],
                    "templates": None,
                    "mood": None,
                    "adult": True if i == 0 else None,
                    "review": ["visual"] if i == 1 else None,
                    "visible": i != 2,
                }
                for i in range(16)
            ]
            pq.write_table(pa.Table.from_pylist(rows), path)
            search = object.__new__(Search)
            search.records = {
                x["id"]: {"id": x["id"], "tags": ["uncurated"]} for x in rows
            }
            search.catalogue = Catalogue(path, search.records)
            search._rank = lambda q, mode, k: list(search.records)
            client = TestClient(app)
            with (
                patch.object(app.state, "search", search, create=True),
                patch.object(app.state, "search_log", None, create=True),
            ):
                params = {"kind": "audience", "value": "Студенты"}
                for page, size in [(1, 12), (2, 1), (3, 0)]:
                    result = client.get(
                        "/api/tag", params={**params, "page": page}
                    ).json()
                    self.assertEqual(result["total"], 13)
                    self.assertEqual(len(result["items"]), size)
                self.assertEqual(
                    client.get(
                        "/api/tag", params={**params, "kind": "adult"}
                    ).status_code,
                    422,
                )
                for i in range(3):
                    self.assertEqual(client.get(f"/api/meme/{i}").status_code, 404)
                    self.assertEqual(client.get(f"/image/{i}").status_code, 404)
                for mode in ("auto", "mistral", "rrf", "candidates"):
                    response = client.get(
                        "/api/search", params={"q": "привет", "mode": mode}
                    )
                    items = response.json()["items"]
                    self.assertEqual([x["id"] for x in items], ["3", "4", "5", "6"])
                    self.assertEqual(items[0]["tags"], ["Студенты"])
                    self.assertIsNone(items[0]["facets"]["mood"])
                    self.assertNotIn("review", items[0])
