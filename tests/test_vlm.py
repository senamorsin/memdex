"""No inference or labels required for the VLM resume tests."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from src.vlm import FORMAT, LIST_FIELDS, fingerprints, load_inputs, predict


class VlmSnapshots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(
            input=root / "memes.parquet",
            partial=root / "partial.parquet",
            ocr=root / "ocr.parquet",
            follow=120,
            limit=None,
        )
        self.manifest = pa.table(
            {
                "id": ["a", "b", "c"],
                "sha256": ["1" * 64, "2" * 64, "3" * 64],
                "image_path": ["a.jpg", "b.jpg", "c.jpg"],
            }
        )
        self.ocr = pa.table({"id": ["c", "a", "b"], "ocr_raw": ["A", None, "B"]})

    def test_stream(self):
        self.assertEqual(load_inputs(self.args), ([], False))
        pq.write_table(self.manifest, self.args.partial)
        self.assertEqual(load_inputs(self.args), ([], False))
        pq.write_table(self.ocr.slice(0, 2), self.args.ocr)
        rows, done = load_inputs(self.args)
        self.assertFalse(done)
        self.assertEqual([r["id"] for r in rows], ["a", "c"])
        self.assertIsNone(rows[0]["ocr_raw"])
        cached = fingerprints(rows)
        pq.write_table(self.manifest.take([2, 1, 0]), self.args.input)
        self.assertEqual(fingerprints(load_inputs(self.args)[0]), cached)
        self.assertFalse(load_inputs(self.args)[1])
        pq.write_table(self.ocr, self.args.ocr)
        rows, done = load_inputs(self.args)
        self.assertTrue(done)
        self.assertEqual([r["id"] for r in rows], ["c", "b", "a"])
        self.assertTrue(cached.items() <= fingerprints(rows).items())
        rows[0]["ocr_raw"] = "D"
        self.assertNotEqual(cached["c"], fingerprints(rows)["c"])

    def test_duplicate_ocr(self):
        pq.write_table(self.manifest, self.args.input)
        pq.write_table(self.ocr.take([0, 1, 1]), self.args.ocr)
        with self.assertRaisesRegex(ValueError, "Duplicate OCR"):
            load_inputs(self.args)

    @patch("src.vlm.encode_image", return_value="placeholder")
    def test_isolated_recovery(self, _):
        requests = []

        def fake_post(url, **kw):
            payload = kw["json"]
            requests.append(payload)
            schema = payload["response_format"]["json_schema"]["schema"]
            required = schema["properties"]["meaning"].get("minLength")
            value = {field: [] for field in LIST_FIELDS}
            value.update(safety_labels={"flags": []}, caption="a", meaning="b" if required else "")
            return SimpleNamespace(
                is_error=False,
                json=lambda: {
                    "usage": {"completion_tokens": 1, "prompt_tokens": 1},
                    "choices": [{"message": {"content": json.dumps(value)}}],
                },
            )

        args = (
            SimpleNamespace(post=fake_post),
            {"id": "a", "image_path": "a.jpg", "ocr_raw": "ocrmarker"},
            {"prompt": "p", "max_side": 416, "options": {"max_tokens": 320}, "format": FORMAT},
        )
        self.assertEqual(predict(*args)["vlm_status"], "error")
        res = predict(*args, recover_missing=True)
        self.assertEqual(res["vlm_status"], "ok")
        self.assertEqual(res["recovery"]["reason"], "meaning missing")
        prompts = [r["messages"][0]["content"][1]["text"] for r in requests]
        self.assertTrue(all("ocrmarker" in p for p in prompts[:3]))
        self.assertNotIn("ocrmarker", prompts[-1])
        self.assertNotIn("minLength", FORMAT["properties"]["meaning"])


if __name__ == "__main__":
    unittest.main()
