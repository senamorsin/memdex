import unittest
import numpy as np
from src.vision import PROFILES, combined, unit


class VisualTest(unittest.TestCase):
    def test_named_profiles(self):
        names = {
            p.method(s, m, d)
            for p in PROFILES
            for s in p.sides
            for m in p.modes
            for d in p.dimensions
        }
        self.assertEqual(len(names), 27)

    def test_alignment_and_truncation(self):
        base = (["a", "b", "c"], np.array([[3.0, 0, 4], [1.0, 1.0, 0.0], [0, 2.0, 4.0]]), 0.0)
        ocr = (["c", "a"], np.array([[1.0, 0, 1.0], [0.0, 3.0, 1.0]]), 0.0)
        ids, mat = combined(base, ocr, "mix20", 2)
        self.assertEqual(ids, base[0])
        np.testing.assert_allclose(mat, [[0.8, 0.2], [2**-0.5, 2**-0.5], [0.2, 0.8]])
        self.assertEqual(mat.dtype, np.float32)
        np.testing.assert_allclose(
            unit(np.array([1.0, 2.0, 3.0]), 2), np.array([1.0, 2.0]) / np.sqrt(5)
        )
