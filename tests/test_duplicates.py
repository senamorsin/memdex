"""Small synthetic copy groups. Never read or edit live votes."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from experiments.quality import after_team
from src import duplicates as dup
from src.facets import Catalogue


class DuplicateTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pair = dup.Pair(
            0, 1, 0.84, 18, 220000, 900000, 30, 150, 210, 0.7, 6, 0.001, 34
        )
        self.rows = [
            {
                "id": k,
                "sha256": k * 64,
                "phash": "abcd",
                "ocr_raw": "same long caption",
                "ocr_confidence": 0.95,
                "image_path": k,
                "source_url": "",
                "language": "en",
                "audience": ["all"],
                "templates": None,
                "mood": None,
                "adult": None,
                "visible": True,
                "review": None,
            }
            for k in ("a", "b", "c")
        ]
        self.table, self.stats = dup.catalogue(self.rows, [self.pair])

    def test_caption_and_image_checks(self):
        self.assertTrue(dup.same(self.pair, "samecaption", "samecaption"))
        self.assertFalse(dup.same(self.pair, "goodmorning", "goodevening"))
        self.assertFalse(dup.same(self.pair, "samecaption1", "samecaption2"))
        self.assertFalse(
            dup.same(self.pair._replace(error=40), "samecaption", "samecaption")
        )
        self.assertEqual(self.stats["copies"], 1)
        aliases, groups, _ = dup.validate(self.table, self.rows)
        self.assertEqual(aliases, {"a": "b"})
        self.assertEqual(groups["a" * 64], "b" * 64)
        self.assertEqual(self.table.num_rows, 2)
        with self.assertRaises(ValueError):
            dup.validate(self.table.slice(1), self.rows)
        self.rows[0]["sha256"] = "changed"
        with self.assertRaises(ValueError):
            dup.validate(self.table, self.rows)

    def test_prefer_unmarked_copy_at_comparable_resolution(self):
        labels = ["samecaption"] * 3
        pair = self.pair._replace(pixels_a=600000)
        self.assertEqual(dup.group_copies(self.rows, [pair], labels, {1})[1], 0)
        self.assertEqual(dup.group_copies(self.rows, [self.pair], labels, {1})[0], 1)

    def test_no_alias_can_bypass_a_hold(self):
        path = self.home / "tags.parquet"
        pq.write_table(pa.Table.from_pylist(self.rows), path)
        allowed = {r["id"]: r["sha256"] for r in self.rows}
        aliases, _, _ = dup.validate(self.table, self.rows)
        cat = Catalogue(path, allowed, aliases=aliases)
        self.assertEqual(cat.unique(["a", "c", "b", "a"]), ["b", "c"])
        self.assertEqual(cat.page("audience", "all", 1, 5), (["b", "c"], 2))
        for k in ("a", "b"):
            filtered = Catalogue(
                path, allowed, aliases=aliases, cleared=allowed.keys() - {k}
            )
            self.assertEqual(filtered.unique(["a", "c", "b"]), ["c"])
            self.assertFalse(filtered.aliases)

    @unittest.skipUnless(
        importlib.util.find_spec("cv2"), "OpenCV needed for offline matching"
    )
    def test_recompressed_crop(self):
        noise = np.random.default_rng(42).integers(0, 256, (340, 360), dtype=np.uint8)
        im = Image.fromarray(noise)
        for i, picture in enumerate([im, im.crop((15, 20, 350, 330))]):
            path = self.home / f"{i}.jpg"
            picture.save(path, quality=95 - i * 8)
            self.rows[i].update(
                image_path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        (pair,) = dup.measure(self.rows[:2], np.eye(2), [(0, 1)])
        self.assertTrue(dup.same(pair, "samecaption", "samecaption"), pair)

    def test_completion_required(self):
        partial = {
            "complete": False,
            "progress": [200, 200, 200, 200, 199],
            "fingerprint": "study",
        }
        final = dict(partial, complete=True, progress=[200] * 5)
        with (
            patch.object(after_team, "snapshot", side_effect=[partial, final]),
            patch.object(after_team.time, "sleep") as sleep,
        ):
            self.assertEqual(after_team.wait_until_done("study"), final)
            sleep.assert_called_once()
        with (
            patch.object(after_team, "publish") as publish,
            self.assertRaises(ValueError),
        ):
            after_team.run(partial)
        publish.assert_not_called()

    def test_published_catalogue_is_reversible(self):
        source = self.home / "indexed.parquet"
        pq.write_table(pa.Table.from_pylist(self.rows), source)
        original = source.read_bytes()
        dest = self.home / "unique.parquet"
        pending = self.home / "pending.parquet"
        pq.write_table(self.table, pending)
        with (
            patch.object(dup, "ROOT", self.home),
            patch.object(dup, "UNIQUE", dest),
            patch.object(after_team, "PENDING", pending),
            patch("src.facets.PATH", source),
            patch(
                "src.clearance.screened",
                return_value={r["id"]: r["sha256"] for r in self.rows},
            ),
        ):
            groups, flagged, stats = after_team.publish({"flagged": ["a" * 64]})
            self.assertEqual(stats["visible"], 1)
            self.assertIn(groups["b" * 64], flagged)
            self.assertEqual(pq.read_table(dest)["reported"].to_pylist(), [True, False])
        self.assertEqual(source.read_bytes(), original)
