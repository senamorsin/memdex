"""The curator summary only exposes counts from a verified screening export."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import FastAPI
from fastapi.testclient import TestClient

from experiments.quality import curator
from experiments.quality.context import digest
from src.content_filter import VERSION
from src.post_screen import REVISION


class CuratorTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = root / "catalogue"
        folder.mkdir()
        self.enterContext(patch.object(curator, "ROOT", root))
        self.enterContext(patch.object(curator, "BASE", root))
        self.screened = folder / "screened.parquet"
        self.previous = folder / "moderation.parquet"
        self.previous.write_bytes(b"synthetic first pass")
        self.meta = {
            "policy": VERSION,
            "rules": digest("src/content_filter.py"),
            "followup": REVISION,
            "secondary_rules": digest("src/post_screen.py"),
            "original": digest(self.previous),
        }
        source = [
            {"id": f"private-{i}", "sha256": f"{i:064x}", "ocr_raw": "private text"}
            for i in range(5)
        ]
        pq.write_table(pa.Table.from_pylist(source), root / "indexed.parquet")
        self.rows = [
            dict(
                r,
                version=VERSION,
                adult=None,
                adult_evidence=None,
                review=None,
                visible=False,
            )
            for r in source
        ]
        self.rows[0].update(visible=True)
        self.rows[1].update(adult=True, adult_evidence=["drugs", "profanity"])
        self.rows[2].update(adult=True, adult_evidence=["previous_adult", "age_marker"])
        self.rows[3].update(review=["visual", "violence", "visual"])
        self.rows[4].update(review=["visual"])
        app = FastAPI()
        app.include_router(curator.router)
        self.client = self.enterContext(TestClient(app))

    def write(self):
        table = pa.Table.from_pylist(self.rows).replace_schema_metadata(self.meta)
        pq.write_table(table, self.screened)

    def test_only_aggregate_counts(self):
        self.write()
        response = self.client.get("/api/curator")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "total": 5,
                "visible": 1,
                "adult": 2,
                "review": 2,
                "adult_groups": {"profanity+drugs": 1, "marker": 1},
                "review_reasons": {"visual": 2, "violence": 1},
            },
        )
        self.assertEqual(self.client.get("/api/curator/private-0").status_code, 404)

    def test_malformed_decisions_do_not_expose_unknown_labels(self):
        for i, patch_row in [
            (0, {"visible": False}),
            (1, {"adult_evidence": ["private reason"]}),
            (2, {"review": ["visual"]}),
            (3, {"visible": True}),
            (4, {"review": ["private reason"]}),
        ]:
            with self.subTest(patch_row=patch_row), patch.dict(self.rows[i], patch_row):
                self.write()
                response = self.client.get("/api/curator")
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("private", response.text)

    def test_missing_stale_or_partial_export(self):
        self.assertEqual(self.client.get("/api/curator").status_code, 503)
        self.write()
        self.previous.write_bytes(b"changed")
        self.assertEqual(self.client.get("/api/curator").status_code, 503)
        self.meta["original"] = digest(self.previous)
        self.rows.pop()
        self.write()
        self.assertEqual(self.client.get("/api/curator").status_code, 503)
