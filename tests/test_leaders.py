"""Operational choices are derived from dev aggregates only."""

import unittest
from pathlib import Path
from src.leaders import leaders, production_plan, superior


class DevLeaders(unittest.TestCase):
    def test_best_of_all_visual_encoders(self):
        def row(name, quality, cost, p95=12):
            return dict(method=name, quality=quality, index_ms=cost, p95_ms=p95)

        rows = [
            row("visual-image", 0.71, 80),
            row("mistral-image", 0.74, 60),
            row("best-within-limits", 0.85, 1000, 50),
            row("slow", 0.86, 700, 51),
            row("best", 0.91, 1200),
        ]
        result = leaders(rows)
        self.assertEqual(result["image"]["method"], "mistral-image")
        self.assertEqual(result["budget"]["method"], "best-within-limits")
        self.assertEqual(result["quality"]["method"], "best")

    def test_no_tradeoff_hidden_by_an_average(self):
        faster = dict(
            hit5=0.8, mrr10=0.9, ndcg10=0.9, recall10=0.9, index_ms=50, p95_ms=5
        )
        slower = dict(
            hit5=0.7, mrr10=0.8, ndcg10=0.8, recall10=0.8, index_ms=90, p95_ms=10
        )
        self.assertTrue(superior(faster, slower))
        self.assertFalse(superior(faster, dict(slower, hit5=0.81)))

    @unittest.skipUnless(
        Path("results/dev/all_procedures.csv").is_file(), "No dev runs yet"
    )
    def test_measured_selection(self):
        plan = production_plan()
        self.assertEqual(plan["procedures"], 1457)
        self.assertEqual(plan["qwen_visual_variants_dominated"], 24)
        self.assertEqual(
            plan["leaders"]["quality"]["method"],
            "qwen35_2b_balanced_cyr_small:mix40:dense",
        )
