import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from experiments.quality.humor_style import features


class HumorStyleTest(unittest.TestCase):
    def test_features_do_not_depend_on_other_rows_or_ids(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.png"
            pic = Image.new("L", (120, 60), 255)
            pic.paste(0, (0, 0, 120, 20))
            pic.save(path)
            row = {
                "image_path": path,
                "ocr_clean": "КОГДА тест!",
                "ocr_blocks": [{"polygon": [[0, 0], [120, 0], [120, 20], [0, 20]]}],
            }
            alone = features([row])
            batch = features(
                [
                    {"image_path": path, "ocr_confidence": np.nan, "ocr_blocks": None},
                    dict(row, id="new", ocr_raw="ignored"),
                ]
            )
            for name in ("style", "layout"):
                self.assertEqual(batch[name].shape[0], 2)
                self.assertTrue(np.isfinite(batch[name]).all())
                np.testing.assert_array_equal(alone[name][0], batch[name][1])
                self.assertFalse(np.array_equal(batch[name][0], batch[name][1]))
            self.assertAlmostEqual(alone["layout"][0, -2], 1 / 6)

    def test_empty_batch(self):
        for matrix in features([]).values():
            self.assertEqual(matrix.ndim, 2)
            self.assertEqual(matrix.shape[0], 0)
