"""Small deterministic tests, no model initialization or external files."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from src import ocr
from src.ocr_metrics import missing_blocks, score_one

import cv2
import numpy as np


class OCRTests(unittest.TestCase):
    def test_order_and_original_coordinates(self):
        def fake_engine(image):
            self.assertEqual(image.shape, (90, 150, 3))
            return [
                ([[6, 54], [60, 54], [60, 81], [6, 81]], "👋", 0.6),
                ([[90, 6], [149, 6], [149, 31], [90, 31]], "Б", 0.9),
                ([[3, 9], [60, 9], [60, 34], [3, 34]], "А", 0.3),
            ]
        with tempfile.TemporaryDirectory() as folder, patch.object(ocr, "ENGINE", fake_engine):
            path = str(Path(folder) / "image.png")
            cv2.imwrite(path, np.zeros((60, 100, 3), np.uint8))
            pred = ocr.infer(("id", path, "upscale", "test"))
        self.assertEqual(pred["ocr_raw"], "А Б\n👋")
        self.assertAlmostEqual(pred["ocr_confidence"], 0.6)
        self.assertEqual(pred["ocr_blocks"][0]["polygon"][0], [2, 6])

    def test_blank_and_error(self):
        with patch.object(ocr, "ENGINE", lambda image: []), patch.object(cv2, "imread") as read:
            read.return_value = np.zeros((60, 100, 3), np.uint8)
            blank = ocr.infer(("id", "unused", "original", "test"))
            read.return_value = None
            error = ocr.infer(("id", "unused", "original", "test"))
        self.assertEqual(blank["ocr_status"], "no_text")
        self.assertIsNone(blank["ocr_raw"])
        self.assertIsNone(blank["ocr_confidence"])
        self.assertEqual(blank["ocr_blocks"], [])
        self.assertEqual(error["ocr_status"], "error")
        self.assertIsNone(error["ocr_blocks"])
        self.assertTrue(error["ocr_error"])

    def test_scores(self):
        self.assertEqual(missing_blocks("тест\nтест", "тест"), (2, ["тест"]))
        self.assertEqual(missing_blocks("А Б", ""), (1, ["аб"]))
        row = dict(ocr_status="ok", ocr_ms=1, ocr_raw="елка №1")
        s = score_one("id", "Ёлка №1", row)
        self.assertEqual(s["char_edits"], 1)
        self.assertEqual(s["folded_char_edits"], 0)
        self.assertEqual(s["word_edits"], 1)
        self.assertEqual(score_one("id", "", row)["false_positive"], 1)


if __name__ == "__main__":
    unittest.main()
