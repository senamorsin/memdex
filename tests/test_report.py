"""Semantic colour cues for readers comparing methods in the PDF."""

import unittest
from src.report import leading_cells, f


class ReportTables(unittest.TestCase):
    def test_quality_high_time_and_errors_low(self):
        rows = [
            ["A", "0,810", "46,1", "9,0%"],
            ["B", "0,811", "210", "7,0%"],
            ["C", "0,811", "44,9", "—"],
        ]
        self.assertEqual(
            leading_cells(rows, [1], [2, 3], []),
            {(1, 1), (2, 1), (2, 2), (1, 3)},
        )

    def test_grouped_comparisons_are_within_metric_and_query_type(self):
        rows = [
            ["scene", "80%", "0,988", "90%", "0,873"],
            ["text", "95%", "0,833", "50%", "0,900"],
        ]
        self.assertEqual(
            leading_cells(rows, [], [], [[1, 3], [2, 4]]),
            {(0, 2), (0, 3), (1, 1), (1, 4)},
        )

    def test_unranked_controls_and_constant_measures(self):
        rows = [["A", "100", "—"], ["B", "100", "12,5"]]
        self.assertFalse(leading_cells(rows, [1], [2], []))
        self.assertFalse(leading_cells(rows, [], [], []))

    def test_half_up_rounding_for_display_only(self):
        self.assertEqual(f(0.8875), "0,888")
        self.assertEqual(f(0.8375, 4), "0,8375")
