"""Synthetic edge maps only, with no private catalogue dependencies."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

OPENCV = importlib.util.find_spec("cv2") is not None
if OPENCV:
    from experiments.quality import mark_templates as marks


@unittest.skipUnless(OPENCV, "Optional OpenCV required")
class TestMarkTemplates(unittest.TestCase):
    def test_detect_shifted_and_reject_partial(self):
        rng = np.random.default_rng(128)
        edge = rng.normal(0, 0.1, size=(5, 200, 300)).astype("f")
        patch_data = rng.normal(0, 10, size=(18, 54)).astype("f")
        edge[0, 80:98, 120:174] += patch_data
        edge[1, 84:102, 110:164] += 0.7 * patch_data
        edge[2, 80:98, 120:147] += patch_data[:, :27]
        edge[3, :18, :54] += patch_data
        rows = [{"sha256": i} for i in range(len(edge))]
        refs = [{"sha256": 0, "box": [0.4, 0.4, 0.58, 0.49]}]
        with patch.object(marks, "_edges", side_effect=lambda r: edge[r["sha256"]]):
            found = marks.detect(rows, refs, workers=2)
        self.assertEqual(set(found), {0, 1})
        self.assertEqual(found[1]["reference"], 0)
        self.assertGreater(found[1]["minimum"], 0.95)
        np.testing.assert_allclose(
            found[1]["box"], [110 / 300, 84 / 200, 164 / 300, 102 / 200]
        )

    def test_require_screened_anchor_and_sufficient_detail(self):
        ref = {"sha256": "a", "box": [0, 0, 0.2, 0.5]}
        with self.assertRaisesRegex(ValueError, "visible"):
            marks.detect([], [ref])
        before = marks.cv.getNumThreads()
        with (
            patch.object(marks, "_edges", return_value=np.zeros((200, 300), "f")),
            self.assertRaisesRegex(ValueError, "detail"),
        ):
            marks.detect([ref], [ref])
        self.assertEqual(marks.cv.getNumThreads(), before)

    def test_detect_source_change(self):
        with (
            patch.object(marks.Path, "read_bytes", return_value=b"changed"),
            self.assertRaisesRegex(ValueError, "Changed"),
        ):
            marks._edges({"image_path": "unused", "sha256": "original"})
