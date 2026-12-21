"""Synthetic candidate, alignment and caption checks, no live images."""

import hashlib
import importlib.util
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.quality import final_duplicates as fd
from src.duplicates import Pair


class FinalDuplicates(unittest.TestCase):
    def test_radius_and_orientation_across_block_boundary(self):
        codes = [1 << i for i in range(64)] + [0xFFFFFFFF] * 32
        codes += [0, 0xFF, 0x1FF, 0xFF]
        rows = [{"phash": f"{code:016x}"} for code in codes]
        expected = {
            (i, j)
            for i, j in combinations(range(len(rows)), 2)
            if i < 97 and (codes[i] ^ codes[j]).bit_count() <= 8
        }
        self.assertEqual(fd.visual_pairs(rows, 97), expected)

    def test_long_ocr_can_propose_but_not_confirm(self):
        texts = ["samecaption1", "samecaption1", "short"] * 2
        self.assertEqual(
            fd.text_pairs(texts, 3), {(0, 1), (0, 3), (0, 4), (1, 3), (1, 4)}
        )
        different = Pair(0, 1, 0.0, 20, 200, 300, 30, 80, 0, 0, 255, 1, 255)
        self.assertFalse(fd.same(different, texts[0], texts[1]))

    def test_shared_template_and_localized_word_change(self):
        pair = Pair(0, 1, 0.0, 2, 200, 300, 5, 65, 110, 0.97, 3, 0.006, 53)
        text = "длиннаятекстоваяподпись"
        self.assertFalse(fd.same(pair, text + "кот", text + "кит"))
        self.assertFalse(fd.same(pair, text + "2", text + "3"))
        self.assertTrue(fd.same(pair, text, text))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required")
    def test_recompressed_pair_and_changed_bytes(self):
        import cv2

        old = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, old)
        cv2.setNumThreads(1)
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        noise = np.random.default_rng(42).integers(0, 256, (340, 360), dtype=np.uint8)
        pic = Image.fromarray(noise)
        rows = []
        for i, image in enumerate([pic, pic.crop((15, 20, 350, 330))]):
            path = home / f"{i}.jpg"
            image.save(path, quality=95 - 8 * i)
            rows.append(
                {
                    "image_path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "phash": "ffffffffffffffff" if i else "0",
                }
            )
        (pair,) = fd.measure(rows, {(0, 1)})
        self.assertTrue(fd.same(pair, "samecaption1", "samecaption1"))
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            fd.measure(rows, {(0, 1)})
