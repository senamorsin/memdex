from argparse import Namespace
import json
import unittest
from unittest.mock import patch

from src.rerank import blend, document, evaluation_grid


class RerankTests(unittest.TestCase):
    def test_blend(self):
        names = ["left", "right"]
        self.assertEqual(names, blend(names, [0.8, 0.3], [-100, 40], 0.25))
        self.assertEqual(names[::-1], blend(names, [0.8, 0.3], [-100, 40], 1))
        self.assertEqual(names, blend(names, [0.8, 0.3], [0, 0], 1))
        self.assertEqual([], blend([], [], [], 1))

    def test_evidence(self):
        row = dict(ocr_raw="мур", caption="Кот", use_cases=["устал"],
                   meaning="Сплю", tags=["шерсть"], synthetic_queries=["не включать"])
        self.assertEqual(document(row), "мур\nКот Сплю устал шерсть")

    def test_gate(self):
        args = Namespace(model="bge", vlm="example", ocr="ocr", mix=40, final=True)
        config = dict(model="bge", vlm="example", ocr="ocr", mix=40, top_k=10, alpha=0.25)
        with patch("src.rerank.Path.read_text", return_value=json.dumps(config)):
            self.assertEqual(evaluation_grid(args), [(10, [0.25])])
            args.mix = 60
            with self.assertRaises(ValueError):
                evaluation_grid(args)


if __name__ == '__main__':
    unittest.main()
