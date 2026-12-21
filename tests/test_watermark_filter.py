"""Small synthetic public catalogue with one retired copy and a shared tag."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from PIL import Image

from experiments.quality.watermark_scan import credit, scan
from src import watermark_filter
from src.api import Search, app
from src.facets import Catalogue


def block(text, x=720, y=950, w=220, h=24):
    return {"text": text, "polygon": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}


class MarkTests(unittest.TestCase):
    def reason(self, *blocks, recurring=()):
        return credit({"ocr_blocks": list(blocks)}, set(recurring), (1000, 1000))

    def test_compact_credits(self):
        title = block("Мой кот", 40, 40, 750, 90)
        for text, reason in [
            ("BoredPanda.con", "brand"),
            ("mgflip.com", "brand"),
            ("iFunnyС", "brand"),
            ("via 9GAG.com", "brand"),
            ("TikTok Lite", "brand"),
            ("@test_user", "handle"),
            ("example.org", "domain"),
            ("тг: мой канал", "channel"),
            ("t.me/test", "channel"),
        ]:
            with self.subTest(text):
                self.assertEqual(self.reason(title, block(text)), reason)
        self.assertEqual(self.reason(block("example.org", 970, 500, 20, 200)), "domain")
        for logo in ("Likee", "0Likee", "е0Likee"):
            self.assertEqual(self.reason(block(logo, 75, 470, 130, 30)), "brand")
        self.assertEqual(self.reason(block("TikTok Цite", 30, 10, 320, 40)), "brand")
        self.assertEqual(
            self.reason(
                title, block("Котики мира", 300, 450), recurring=["котикимира"]
            ),
            "recurring",
        )

    def test_preserve_dialogue_and_in_text_mentions(self):
        title = block("Мой кот", 40, 400, 750, 90)
        for b in [
            block("Я живу на example.org"),
            block("Доброе утро"),
            block("Вчера писал @test_user"),
            block("@test_user", 100, 30),
            block("example.org", 410, 475, 65, 20),
            block("TikTok", 360, 500, 140, 25),
            block("Likee", 400, 480, 120, 25),
            block("Мы смотрим Likee", 35, 475, 185, 35),
            block("example.org", 90, 300, 820, 120),
            block("Сегодня все сделали в Mematic"),
            {"text": "@test_user", "polygon": None},
        ]:
            with self.subTest(text=b["text"]):
                self.assertIsNone(self.reason(title, b))
        self.assertIsNone(
            self.reason(title, block("Сегодня", 400, 710), recurring=["сегодня"])
        )

    def test_scan_separates_manual_and_ocr_decisions(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "example.png"
        Image.new("L", (1000, 1000)).save(path)
        rows = [
            {"id": k, "sha256": k * 64, "image_path": str(path), "ocr_blocks": blocks}
            for k, blocks in [
                ("a", None),
                ("b", [block("imgflip.com")]),
                ("c", [block("Мой кот")]),
            ]
        ]
        result = scan(rows, [{"sha256": "a" * 64}])
        self.assertEqual(result["marked"], {"a" * 64: "reviewed", "b" * 64: "brand"})
        with self.assertRaises(ValueError):
            scan(rows, [{"sha256": "d" * 64}])

    def test_snapshot_and_selection(self):
        public = {"a": "a" * 64, "b": "b" * 64}
        scan = {
            "version": 1,
            "snapshot": watermark_filter.snapshot(public),
            "marked": {"a" * 64: "reviewed"},
        }
        self.assertEqual(watermark_filter.exclusions(scan, public), {"a"})
        with self.assertRaises(ValueError):
            watermark_filter.exclusions(scan, dict(public, b="c" * 64))
        for bad in [
            {"c" * 64: "brand"},
            {"a" * 64: "omit"},
            {"a" * 64: "brand", "b" * 64: "domain"},
        ]:
            with self.assertRaises(ValueError):
                watermark_filter.exclusions(dict(scan, marked=bad), public)

    def test_apply_to_all_routes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "facets.parquet"
        keys = ["a", "b", "c", "d"]
        rows = [
            {
                "id": k,
                "visible": True,
                "adult": None,
                "review": None,
                "templates": None,
                "mood": None,
                "audience": ["all"] + ([] if k == "c" else ["rare"]),
            }
            for k in keys
        ]
        pq.write_table(pa.Table.from_pylist(rows), path)
        engine = object.__new__(Search)
        engine.cleared = {k: k * 64 for k in keys if k != "d"}
        engine.catalogue = Catalogue(
            path, keys, cleared=engine.cleared, aliases={"b": "a"}
        )
        manifest = root / "marks.json"
        public = {"a": "a" * 64, "c": "c" * 64}
        manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "snapshot": watermark_filter.snapshot(public),
                    "marked": {"a" * 64: "template"},
                }
            )
        )
        engine.watermark_count = watermark_filter.apply(
            engine.catalogue, engine.cleared, manifest
        )
        self.assertEqual(engine.watermark_count, 1)
        self.assertEqual(
            engine.catalogue.options(),
            [{"key": "audience", "value": "all", "count": 1}],
        )
        self.assertFalse(engine.catalogue.aliases)
        engine.records = {k: {"id": k} for k in keys}
        engine._rank = lambda *args: keys
        engine.meta = {"scope": "full", "model": "test"}
        engine.cpu = True
        engine.reranker = engine.hybrid = None
        engine.vec = engine.visual = {}
        with (
            patch.object(app.state, "search", engine, create=True),
            patch.object(app.state, "search_log", None, create=True),
        ):
            client = TestClient(app)
            info = client.get("/api/info").json()
            self.assertEqual(info["count"], 1)
            self.assertEqual(info["watermark_count"], 1)
            self.assertTrue(all(x["id"] == "c" for x in info["examples"]))
            for k in ("a", "b", "d"):
                for route in ["/api/meme/", "/image/"]:
                    self.assertEqual(client.get(route + k).status_code, 404)
            for route in ["/api/tag?kind=audience&value=all", "/api/search?q=test"]:
                self.assertEqual(
                    [x["id"] for x in client.get(route).json()["items"]], ["c"]
                )
