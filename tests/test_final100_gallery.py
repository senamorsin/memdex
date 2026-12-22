"""Use synthetic records only. No generation services or image files are needed."""

import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.quality.final100_gallery import export


def example(index):
    return {
        "index": index,
        "group": "character",
        "topic": "Кот на окне",
        "prompt": "Кот сидит на белом подоконнике.",
        "caption": "Дозор",
        "flux_prompt": "Cat on a windowsill. Visual style: cartoon.",
        "translated": True,
        "total_s": 6.2,
        "idea_s": 1.1,
        "translation_s": 0.1,
        "queue_s": 0,
        "render_s": 5,
        "scores": {
            "idea": {"score": 2, "evidence": "Тема сохранена."},
            "final": {"score": 1, "evidence": "Кота видно частично."},
            "flux": {"score": 0, "evidence": "Не видно окна."},
        },
    }


class FinalGalleryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "index.html"

    def test_round_trip_preserves_gaps_and_untrusted_text(self):
        rows = [example(i) for i in range(1, 102) if i != 3]
        rows[0]["caption"] = '</ScRiPt><img src="bad" onerror="bad()">\nЁж & «🐈»'
        rows[1]["scores"]["idea"]["evidence"] = "<!-- <script> @rows@"
        rows[-1].update(translated=False, flux_prompt="Кот. Visual style: cartoon.")
        export(self.root, rows)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        html = self.path.read_text(encoding="utf-8")
        block = re.search(
            r'<script type="application/json" id="rows">(.*?)</script>', html, re.DOTALL
        )
        self.assertIsNotNone(block)
        self.assertNotIn("<", block[1])
        self.assertEqual(json.loads(block[1]), rows)

    def test_rejects_non_numeric_paths_and_invalid_ratings_before_replacing(self):
        export(self.root, [example(1)])
        original = self.path.read_bytes()
        for index in ("../001", -1, True):
            with self.assertRaises(ValueError):
                export(self.root, [example(index)])
        for score in (-1, 3, 0.5, False, "1"):
            row = example(2)
            row["scores"]["flux"]["score"] = score
            with self.assertRaises(ValueError):
                export(self.root, [row])
        self.assertEqual(self.path.read_bytes(), original)
