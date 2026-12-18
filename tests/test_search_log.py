"""Local search history integration tests without server startup or inference."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import chdir, closing
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from experiments.export_searches import export
from src.api import app
from src.search_log import SearchLog


class Stub:
    meta = {"scope": "validation"}
    vec = {}

    def search(self, q, mode, k):
        if q == "сбой":
            raise RuntimeError("Simulated search failure")
        if q == "нет совпадений":
            return []
        return ["y31", "f350", "y58", "f444"][:k]

    def details(self, key, mode="auto"):
        return {"id": key, "mode": mode}


class SearchLogTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "data/private/searches.sqlite3"
        self.log = SearchLog(self.path)
        for key, value in (("search", Stub()), ("search_log", self.log)):
            if hasattr(app.state, key):
                self.addCleanup(setattr, app.state, key, getattr(app.state, key))
            else:
                self.addCleanup(delattr, app.state, key)
            setattr(app.state, key, value)
        # Entering TestClient as a context manager would start the real models.
        self.client = TestClient(app, raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def rows(self):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(row) for row in db.execute("SELECT * FROM searches ORDER BY id")
            ]

    def test_repeated_searches_keep_original_text_origin_and_order(self):
        text = "Ёжик, «ещё» 🦔"
        origins = ["typed", "typed", "example", "switch", "navigation", "retry", "api"]
        for origin in origins:
            params = {"q": text, "mode": "bm25", "k": 2}
            if origin != "api":
                params["origin"] = origin
            response = self.client.get("/api/search", params=params)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(
                [x["id"] for x in response.json()["items"]], ["y31", "f350"]
            )
        rows = self.rows()
        self.assertEqual([r["origin"] for r in rows], origins)
        self.assertEqual(len({r["id"] for r in rows}), len(origins))
        for row in rows:
            self.assertEqual(row["query_text"], text)
            self.assertEqual(
                (row["mode"], row["k"], row["scope"]), ("bm25", 2, "validation")
            )
            self.assertEqual(row["status"], "ok")
            self.assertEqual(json.loads(row["result_ids"]), ["y31", "f350"])
            self.assertGreaterEqual(row["elapsed_ms"], 0)
            self.assertEqual(
                datetime.fromisoformat(row["created_at"]).utcoffset(), timedelta(0)
            )
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_failure_empty_result_and_interrupted_search(self):
        self.assertEqual(
            self.client.get("/api/search", params={"q": "сбой"}).status_code, 500
        )
        response = self.client.get("/api/search", params={"q": "нет совпадений"})
        self.assertEqual(response.json()["items"], [])
        row_id = self.log.begin("в очереди", "auto", "typed", "full", 4)
        failed, empty, pending = self.rows()
        self.assertEqual(failed["status"], "error")
        self.assertIsNone(failed["result_ids"])
        self.assertGreaterEqual(failed["elapsed_ms"], 0)
        self.assertEqual(empty["status"], "ok")
        self.assertEqual(json.loads(empty["result_ids"]), [])
        self.assertEqual((pending["id"], pending["status"]), (row_id, "pending"))
        self.assertIsNone(pending["result_ids"])
        self.assertIsNone(pending["elapsed_ms"])

    def test_page_and_invalid_searches_do_not_write(self):
        for path in ("/", "/experiments", "/api/meme/y31"):
            self.assertEqual(self.client.get(path).status_code, 200)
        for params in (
            {},
            {"q": ""},
            {"q": "  \t "},
            {"q": "пример", "origin": "unknown"},
        ):
            self.assertEqual(
                self.client.get("/api/search", params=params).status_code, 422
            )
        self.assertEqual(self.rows(), [])

    def test_private_files_and_history_have_no_http_route(self):
        self.log.begin("приватный запрос", "auto", "typed", "validation", 4)
        self.assertEqual(export(self.path, self.path.with_suffix(".parquet")), 1)
        with chdir(self.root):
            self.assertTrue(Path("data/private/searches.sqlite3").is_file())
            for path in (
                "/data/private/searches.sqlite3",
                "/data/private/searches.sqlite3-wal",
                "/data/private/searches.parquet",
                "/api/searches",
            ):
                self.assertEqual(self.client.get(path).status_code, 404, path)

    def test_export_typed_keeps_only_successful_manual_submissions(self):
        for origin, text in (
            ("typed", "кот"),
            ("typed", "кот"),
            ("example", "пример"),
            ("retry", "повтор"),
            ("typed", "сбой"),
        ):
            response = self.client.get(
                "/api/search", params={"q": text, "origin": origin}
            )
            self.assertEqual(response.status_code, 500 if text == "сбой" else 200)
        self.log.begin("не закончен", "auto", "typed", "full", 4)
        output = self.path.with_suffix(".parquet")
        self.assertEqual(export(self.path, output, typed_only=True), 2)
        rows = pq.read_table(output).to_pylist()
        self.assertEqual([r["query_text"] for r in rows], ["кот", "кот"])
        self.assertEqual(rows[0]["result_ids"], ["y31", "f350", "y58", "f444"])
        self.assertEqual(output.stat().st_mode & 0o777, 0o600)
        self.assertEqual(len(self.rows()), 6)
