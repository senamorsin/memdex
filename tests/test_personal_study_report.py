"""Only ephemeral SQLite data. Construct tables using the application's schema."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.personal_study_report import report
from src.personal_study import Store


class StudyReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "study #1.sqlite3"
        self.store = Store(self.db)

    def test_missing_and_empty_data(self):
        missing = self.db.with_name("absent.db")
        self.assertEqual(report(missing)["status"], "missing")
        self.assertFalse(missing.exists())
        missing.touch()
        self.assertEqual(report(missing)["status"], "empty")
        result = report(self.db)
        self.assertEqual(result["comparisons"], [])
        self.assertIsNone(result["ab"]["normal"]["save10"])
        self.assertIsNone(result["ab"]["save10_delta_ci95"])

    def test_blind_vote_equal_weight_and_settings(self):
        options = '{"weight":0.1,"categories":false}'
        later = '{"categories":false, "weight":0.1}'
        rows = [
            ("secret-a", "personal", options, "left", "left", 0.2, 0.4),
            ("secret-a", "personal", later, "right", "right", 0.2, 0.4),
            ("secret-b", "personal", later, "right", "left", None, 0.5),
            ("secret-c", "personal", options, "left", "tie", 0.8, 0.6),
            ("secret-d", "personal", options, "left", "skip", None, None),
            ("secret-e", "personal", options, "right", None, None, None),
            ("secret-a", "feed", options, "left", "right", None, None),
            ("secret-a", "personal", '{"weight":0.05}', "left", None, None, None),
        ]
        with self.store.connection() as db:
            for i, (user, kind, opts, side, vote, base, test) in enumerate(rows):
                stats = json.dumps(
                    {
                        "control": {"diversity": base},
                        "variant": {"diversity": test},
                        "shift": 1,
                        "overlap": 0.9,
                    }
                )
                db.execute(
                    "INSERT INTO pairs VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        str(i),
                        user,
                        f"secret-{i}",
                        kind,
                        opts,
                        side,
                        stats,
                        int(i == 0),
                        vote,
                        None,
                        "skip" if vote else None,
                    ),
                )
        before = self.db.read_bytes()
        result = report(self.db, samples=200)
        self.assertEqual(before, self.db.read_bytes())
        self.assertNotIn("secret", json.dumps(result))
        self.assertEqual(len(result["comparisons"]), 3)
        primary = next(row for row in result["comparisons"] if row["pairs"] == 6)
        self.assertEqual(primary["fallback"], 1)
        votes = primary["votes"]["choice"]
        self.assertEqual((votes["wins"], votes["losses"], votes["ties"]), (2, 1, 1))
        self.assertEqual((votes["skipped"], votes["missing"]), (1, 1))
        self.assertEqual((votes["participants"], votes["answers"]), (3, 4))
        self.assertEqual(votes["win_rate"], 0.5)
        self.assertLess(votes["ci95"][0], votes["win_rate"])
        self.assertGreater(votes["ci95"][1], votes["win_rate"])
        self.assertIsNone(primary["votes"]["relevance"]["win_rate"])
        self.assertEqual(primary["votes"]["diversity"]["skipped"], 5)
        metrics = primary["metrics"]
        self.assertEqual(metrics["diversity"]["pairs"], 3)
        self.assertEqual(metrics["diversity"]["participants"], 2)
        self.assertAlmostEqual(metrics["diversity"]["delta"], 0)
        self.assertAlmostEqual(metrics["overlap"]["mean"], 0.9)
        self.assertIsNone(metrics["coverage"]["delta"])

    def expose(
        self,
        user,
        key,
        session,
        arm,
        shown=100,
        n=10,
        offset=0,
        elapsed=100,
        cached=0,
        error=0,
        reform=0,
        fallback=0,
        saves=(),
    ):
        with self.store.connection() as db:
            db.execute(
                "INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    user,
                    key,
                    session,
                    arm,
                    shown,
                    json.dumps([f"item-{j}" for j in range(n)]),
                    offset,
                    elapsed,
                    42,
                    fallback,
                    cached,
                    error,
                    reform,
                ),
            )
            db.executemany(
                "INSERT INTO saves VALUES(?,?,?,?)",
                [(user, key, pos, stamp) for pos, stamp in saves],
            )

    def test_session_conversion_absolute_positions_p95_and_counts(self):
        self.expose("a", "e1", "s1", "normal", elapsed=100)
        self.expose(
            "a",
            "e2",
            "s1",
            "normal",
            shown=102,
            elapsed=200,
            reform=1,
            fallback=1,
            saves=[(1, 105), (3, 104)],
        )
        self.expose(
            "a",
            "e3",
            "s1",
            "normal",
            shown=103,
            offset=10,
            elapsed=5000,
            saves=[(11, 104)],
        )
        self.expose("a", "e4", "s2", "normal", n=0, elapsed=5000, cached=1)
        self.expose("b", "e1", "s1", "normal", n=0, error=1, elapsed=5000)
        self.expose(
            "c", "e1", "s1", "personal", offset=9, n=2, saves=[(10, 110), (11, 102)]
        )
        self.expose(
            "d", "e1", "s1", "personal", n=2, saves=[(0, 104), (1, 98), (3, 106)]
        )
        self.expose("e", "e1", "s1", "personal")
        self.expose("e", "e2", "s2", "normal")
        result = report(self.db)
        self.assertEqual(result, report(self.db))
        self.assertNotIn("item-", json.dumps(result))
        stats = result["ab"]
        normal, personal = stats["normal"], stats["personal"]
        self.assertEqual(stats["excluded_crossovers"], 1)
        self.assertEqual(
            (normal["exposures"], normal["sessions"], normal["participants"]), (5, 3, 2)
        )
        self.assertAlmostEqual(normal["save10"], 1 / 3)
        self.assertEqual(normal["save10_ci95"], [0, 0.5])
        self.assertEqual(normal["render_samples"], 2)
        self.assertEqual(normal["p95_ms"], 195)
        self.assertEqual(normal["error_rate"], 0.2)
        self.assertEqual(normal["empty_rate"], 0.25)
        self.assertEqual(normal["fallback_rate"], 0.2)
        self.assertAlmostEqual(normal["reformulation_rate"], 1 / 3)
        self.assertEqual(normal["first_save_mean_s"], 4)
        self.assertEqual(personal["first_save_median_s"], 10)
        self.assertEqual(personal["save10"], 0.5)
        self.assertAlmostEqual(stats["save10_delta"], 1 / 6)
        self.assertAlmostEqual(stats["save10_relative_delta"], 0.5)
        self.assertEqual(stats["p95_ms_delta"], -95)
        self.assertEqual(stats["save10_delta_ci95"], [-0.5, 1.0])
        self.assertIsNone(stats["save10_relative_delta_ci95"])

    def test_zero_control_and_one_participant_per_arm(self):
        self.expose("a", "x", "s", "normal", n=0)
        self.expose("b", "x", "s", "personal", saves=[(10, 102)])
        stats = report(self.db)["ab"]
        self.assertEqual(stats["save10_delta"], 1)
        self.assertIsNone(stats["save10_relative_delta"])
        self.assertIsNone(stats["save10_delta_ci95"])
        self.assertIsNone(stats["normal"]["first_save_mean_s"])
