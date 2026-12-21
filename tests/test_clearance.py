"""Access checks use a two-record synthetic archive, never the active search log."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from src import clearance
from src.api import Search, app
from src.content_filter import VERSION
from src.facets import Catalogue


class StricterCatalogue(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.parquet"
        self.overlay = self.root / "moderation.parquet"
        self.rows = []
        self.ids = ["hidden", "clear", "old"]
        self.files = {}
        for k in self.ids:
            path = self.root / (k + ".jpg")
            path.write_bytes(k.encode())
            self.files[k] = path
            self.rows.append(
                {
                    "id": k,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "version": VERSION,
                    "adult": None,
                    "adult_evidence": None,
                    "review": None,
                    "visible": k != "old",
                    "templates": None,
                    "mood": None,
                    "audience": ["Общее"],
                }
            )
        pq.write_table(pa.Table.from_pylist(self.rows), self.source)
        self.rows[0].update(visible=False, review=["profanity"])
        self.rows[2].update(visible=True)
        self.write(self.rows)

    def write(self, rows, policy=VERSION, correct=True):
        rule_hash = hashlib.sha256(
            Path("src/content_filter.py").read_bytes()
        ).hexdigest()
        meta = {"policy": policy, "rules": rule_hash if correct else "wrong"}
        pq.write_table(
            pa.Table.from_pylist(rows).replace_schema_metadata(meta), self.overlay
        )

    def test_hash_version_and_completeness(self):
        self.assertEqual(
            set(clearance.screened(self.overlay, self.source)), {"clear", "old"}
        )
        for data in [
            self.rows[:2],
            self.rows + [self.rows[1]],
            self.rows[:2] + [dict(self.rows[2], sha256="bad")],
        ]:
            self.write(data)
            with self.assertRaises(ValueError):
                clearance.screened(self.overlay, self.source)
        for policy, code in [("other", True), (VERSION, False)]:
            self.write(self.rows, policy, code)
            with self.assertRaises(ValueError):
                clearance.screened(self.overlay, self.source)
        self.write([dict(r, adult_evidence=["term"]) for r in self.rows])
        self.assertFalse(clearance.screened(self.overlay, self.source))
        with (
            patch.dict("os.environ", {"MEMDEX_CONTENT_FILTER": "nonboolean"}),
            self.assertRaises(ValueError),
        ):
            clearance.enabled()

    def test_explicit_age_label_never_releases_reviewed_copies(self):
        rows = [dict(r, adult=True, adult_evidence=["marker"], visible=False)
                for r in self.rows]
        self.write(rows)
        extra = {}
        public = clearance.screened(self.overlay, self.source, age_only=extra)
        self.assertEqual(set(extra), {"clear", "old"})
        self.assertFalse(public)
        catalogue = Catalogue(self.overlay, self.ids, cleared=public, age_only=extra,
                              aliases={"hidden": "old"})
        self.assertFalse(catalogue.items)
        self.assertEqual(set(catalogue.with_age_items().items), {"clear"})

    def test_search_tags_home_favorites_and_raw_path(self):
        search = object.__new__(Search)
        search.cleared = clearance.screened(self.overlay, self.source)
        search.records = {
            k: {"id": k, "image_path": self.files[k], "tags": []} for k in self.ids
        }
        search._rank = lambda q, mode, k: self.ids
        search.meta = {"scope": "full", "model": "demo"}
        search.cpu = True
        search.hybrid = None
        search.reranker = None
        search.visual = {}
        search.vec = {}
        search.catalogue = Catalogue(self.source, self.ids, cleared=search.cleared)
        self.assertEqual(list(search.catalogue.items), ["clear"])
        with (
            patch.object(app.state, "search", search, create=True),
            patch.object(app.state, "search_log", None, create=True),
        ):
            client = TestClient(app)
            for key in ("hidden", "old"):
                for path in ("/api/meme/", "/image/"):
                    self.assertEqual(client.get(path + key).status_code, 404)
            self.assertEqual(client.get("/api/meme/clear").status_code, 200)
            self.assertEqual(client.get("/image/clear").content, b"clear")
            info = client.get("/api/info").json()
            self.assertTrue(info["screened"])
            self.assertEqual(info["count"], 1)
            report = self.root / "numbers.pdf"
            with patch("src.api.MODELS_REPORT", report):
                self.assertEqual(client.get("/report.pdf").status_code, 404)
                report.write_bytes(b"aggregate only")
                self.assertEqual(client.get("/report.pdf").content, b"aggregate only")
            for mode in [
                "auto",
                "base",
                "bm25",
                "rrf",
                "mistral",
                "rerank",
                "vision",
                "desc",
                "ocr",
                "candidates",
            ]:
                response = client.get("/api/search", params={"q": "тест", "mode": mode})
                self.assertEqual([x["id"] for x in response.json()["items"]], ["clear"])
            tags = client.get(
                "/api/tag", params={"kind": "audience", "value": "Общее"}
            ).json()
            self.assertEqual(tags["total"], 1)
            self.assertEqual(tags["items"][0]["id"], "clear")
            self.files["clear"].write_bytes(b"different photo")
            self.assertEqual(client.get("/image/clear").status_code, 404)

    def test_existing_filter_is_applied_before_loading_models(self):
        self.write(self.rows, policy="stale")
        with (
            patch.dict("os.environ", {"MEMDEX_CONTENT_FILTER": "0"}),
            patch.object(clearance, "overlay", return_value=self.overlay),
            patch.object(Path, "read_text", return_value=json.dumps({"file": str(self.source)})),
            patch("src.api.load_encoder") as encoder,
        ):
            with self.assertRaisesRegex(ValueError, "screening version"):
                Search("full")
            encoder.assert_not_called()

    def test_changed_original_needs_new_post_audit_export(self):
        from src.post_screen import REVISION

        updated = self.root / "screened.parquet"
        data = pq.read_table(self.overlay)
        metadata = {
            **data.schema.metadata,
            "followup": REVISION,
            "original": hashlib.sha256(self.overlay.read_bytes()).hexdigest(),
            "secondary_rules": hashlib.sha256(
                Path("src/post_screen.py").read_bytes()
            ).hexdigest(),
        }
        pq.write_table(data.replace_schema_metadata(metadata), updated)
        self.assertIn("clear", clearance.screened(updated, self.source))
        self.write(self.rows[:2])
        with self.assertRaises(ValueError):
            clearance.screened(updated, self.source)

    def test_demo_and_legacy_survey(self):
        from experiments import humor

        demo = Catalogue(None, self.ids, cleared={"old": None, "clear": None})
        self.assertNotIn("hidden", demo.items)
        with (
            patch.dict("os.environ", {"MEMDEX_CONTENT_FILTER": "1"}),
            patch.object(humor, "FACETS", self.source),
            patch.object(clearance, "overlay", return_value=self.overlay),
        ):
            self.assertEqual(set(humor.approved()), {"clear"})
            self.assertEqual(len(humor.approvals_version()), 2)
