"""Private input preparation on synthetic metadata and temporary files only."""

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from experiments.quality import final_input as fi


class FinalInput(unittest.TestCase):
    def setUp(self):
        folder = fi.OUT if fi.OUT.is_dir() else None
        self.root = Path(
            self.enterContext(tempfile.TemporaryDirectory(dir=folder))
        ).resolve()

    def test_check_each_duplicate_hash_and_detect_new_files(self):
        source = self.root / "source"
        source.mkdir()
        original = source / "a.jpg"
        duplicate = source / "b.jpg"
        original.write_bytes(b"test")
        duplicate.write_bytes(original.read_bytes())
        key = fi.sha(original)
        row = {
            "id": key,
            "sha256": key,
            "image_path": str(original),
            "copies": 2,
            "sources": ["source"],
            "locations": [
                {"folder": "source", "filename": p.name} for p in (original, duplicate)
            ],
        }
        self.assertEqual(fi.verify([row], self.root, ("source",)), 2)
        duplicate.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            fi.verify([row], self.root, ("source",))
        duplicate.write_bytes(original.read_bytes())
        (source / "c.jpg").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "locations"):
            fi.verify([row], self.root, ("source",))

    def test_detect_malformed_and_ignore_partial_vision_cache(self):
        path = self.root / "vision"
        scores = [0.1, 0.1, 0.6, 0.1, 0.1]
        data = json.dumps({"sha256": "image", "scores": scores})
        path.write_text(data + "\n" + data[:15])
        self.assertEqual(fi.vision_cache(path), {"image": scores})
        self.assertEqual(path.read_text(), data + "\n" + data[:15])
        for bad in ([1.0], [1.01, -0.01, 0, 0, 0], [1, 0, 0, 0, 1], [float("nan")] * 5):
            path.write_text(json.dumps({"sha256": "image", "scores": bad}) + "\n")
            with self.assertRaises(ValueError):
                fi.vision_cache(path)

    def test_fallback_export_preserves_original_status_and_all_rows(self):
        rows = [{"id": k, "sha256": k, "status": "ok"} for k in ("a", "b")]
        ocr = {}
        for row in rows:
            fi.add_ocr(
                ocr,
                {"id": row["id"], "ocr_status": "no_text", "ocr_error": None},
                "main",
            )
        fi.add_ocr(ocr, {"id": "a", "ocr_status": "ok", "ocr_error": None}, "alternate")
        fi.add_ocr(ocr, {"id": "a", "ocr_status": "ok", "ocr_error": None}, "later")
        scores = [0.05, 0.01, 0.92, 0.01, 0.01]
        vision = {r["id"]: (scores, "fresh") for r in rows}
        final = self.root / "records.parquet"
        fi.publish(rows, ocr, vision, final)
        table = pq.read_table(final)
        self.assertEqual(
            json.loads(table.schema.metadata[b"vision_classes"]), fi.CLASSES
        )
        self.assertEqual(table["id"].to_pylist(), ["a", "b"])
        self.assertEqual(table["ocr_status"].to_pylist(), ["ok", "no_text"])
        self.assertEqual(table["ocr_origin"].to_pylist(), ["alternate", "main"])
        self.assertEqual(table["ocr_fallback_from"].to_pylist(), ["main:no_text", None])
        for r in table.to_pylist():
            result = fi.moderation.classify(r, r["vision"])
            self.assertAlmostEqual(result["risk_score"], 0.03)
