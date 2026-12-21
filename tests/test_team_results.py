"""Private progress views use a mocked snapshot, never the active questionnaire."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from experiments.quality import team_results


class TeamResults(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.home / "summary.json"
        self.enterContext(patch.object(team_results, "SUMMARY", self.file))
        self.extra = self.home / "comparison.json"
        self.enterContext(patch.object(team_results, "COMPARISON", self.extra))
        self.state = {
            "progress": [200] * 5,
            "complete": True,
            "votes": [{"person": 1, "id": "private"}],
            "flagged": ["private"],
            "fingerprint": "private-study",
        }
        self.enterContext(
            patch.object(team_results, "snapshot", return_value=self.state)
        )
        app = FastAPI()
        app.include_router(team_results.router)
        self.client = self.enterContext(TestClient(app))

    def test_page(self):
        page = self.client.get("/team-results")
        self.assertEqual(page.status_code, 200)
        self.assertIn("/study/team-results.js", page.text)

    def test_only_progress_before_completion_and_matching_results(self):
        self.state["progress"][-1] -= 1
        self.state["complete"] = False
        self.file.write_text("invalid")
        self.assertEqual(self.data(), {"progress": self.state["progress"]})
        self.state["progress"][-1] = 200
        self.state["complete"] = True
        self.file.unlink()
        self.assertEqual(self.data(), {"progress": [200] * 5})
        self.file.write_text(json.dumps({"fingerprint": "another study"}))
        self.assertEqual(self.data(), {"progress": [200] * 5})

    def data(self):
        response = self.client.get("/api/team-results")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("private", response.text)
        return response.json()

    def summary(self):
        model = {
            "auc": None,
            "ap": 0.1,
            "accuracy": 0.5,
            "balanced_accuracy": None,
            "raw": "private",
        }
        report = {
            "fingerprint": "private-study",
            "completed_at": "2026-12-19T12:00:00+00:00",
            "cleaning": {
                "source": 100,
                "unique": 95,
                "copies": 5,
                "groups": 3,
                "cleaned_captions": 2,
                "visible": 80,
                "ids": ["private"],
            },
            "evaluation": {
                "votes": 990,
                "n": 988,
                "groups": 580,
                "conflicts": 1,
                "rate": 0.3,
                "folds": 5,
                "models": {"ocr_clean": model, "private": model},
                "examples": ["private"],
            },
        }
        self.file.write_text(json.dumps(report))
        return report

    def test_report_contains_only_numeric_metrics_and_timestamp(self):
        report = self.summary()
        data = self.data()
        self.assertEqual(
            set(data), {"progress", "completed_at", "cleaning", "evaluation"}
        )
        self.assertEqual(data["evaluation"]["models"]["ocr_clean"]["accuracy"], 0.5)
        report["evaluation"]["models"]["ocr_clean"]["accuracy"] = "private"
        self.file.write_text(json.dumps(report))
        response = self.client.get("/api/team-results")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)

    def test_comparison_is_optional_aggregate_only_and_tied_to_snapshot(self):
        report = self.summary()
        scores = {"v2": 0.56, "five": 0.61, "strict": 0.58, "zero": 0.55, "mixed": 0.62}
        comparison = {
            "fingerprint": report["fingerprint"],
            "completed_at": report["completed_at"],
            "vlm": {
                "memes": 570,
                "votes": 938,
                "auc": {**scores, "private": 0.81},
                "delta_ci95": [-0.01, 0.11],
                "predictions": ["private"],
            },
            "ranking": {
                "methods": 20,
                "development": {"memes": 400, "v2": 0.55, "blend": 0.59},
                "holdout": {"memes": 180, "v2": 0.54, "blend": 0.55, "id": "private"},
            },
        }
        self.extra.write_text(json.dumps(comparison))
        result = self.data()["comparison"]
        self.assertEqual(set(result), {"vlm", "ranking"})
        self.assertEqual(result["vlm"]["auc"], scores)
        self.assertEqual(result["ranking"]["holdout"]["blend"], 0.55)
        for change in (
            {"fingerprint": "another study"},
            {"completed_at": "2026-12-19T13:00:00+00:00"},
            {"vlm": {**comparison["vlm"], "memes": 580}},
            {"vlm": {**comparison["vlm"], "delta_ci95": [0.1, -0.3]}},
            {"vlm": {**comparison["vlm"], "auc": {**scores, "zero": 2}}},
        ):
            self.extra.write_text(json.dumps({**comparison, **change}))
            self.assertNotIn("comparison", self.data())
        self.extra.write_text("{")
        self.assertIn("evaluation", self.data())

    def test_panel_matches_snapshot_and_only_exposes_aggregate_fields(self):
        from itertools import combinations

        self.summary()
        snap = self.home / "completed.json"
        snap.write_text("private")
        stamp = team_results.digest(snap)
        drops = [list(d) for n in range(3) for d in combinations(range(1, 6), n)]
        metric = {"estimate": 0.6}
        stats = {"agreement": metric, "fleiss": metric, "auc": metric}
        panel = {
            "source": stamp,
            "memes": 86,
            "three_two": 39,
            "four_one": 36,
            "unanimous": 11,
            "viewers": ["private"],
            "all": stats,
            "omit": [{"excluded": d, **stats} for d in drops[1:]],
            "pairs": [
                {"pair": d, "agreement": metric, "id": "private"} for d in drops[6:]
            ],
        }
        scores = {
            ",".join(map(str, d)) or "none": {"auc": 0.55, "ci95": [-0.01, 0.02]}
            for d in drops
        }
        result = {
            "source": stamp,
            "memes": 580,
            "votes": 988,
            "models": {"prior_joint": {"training_exclusions": scores}},
        }
        (self.home / "agreement.json").write_text(json.dumps(panel))
        (self.home / "ablation.json").write_text(json.dumps(result))
        self.assertEqual(len(self.data()["agreement"]["models"]), 16)
        snap.write_text("changed")
        self.assertNotIn("agreement", self.data())

    def test_weights_show_only_average_metrics(self):
        self.summary()
        snap = self.home / "completed.json"
        snap.write_text("private")
        row = {
            key: {"mean_auc": 0.55, "details": "private"}
            for key in ("equal", "agreement", "kappa")
        }
        stats = {
            "source": team_results.digest(snap),
            "groups": 580,
            "votes": 988,
            "changed": 75,
            "flipped": 15,
            "repeats": 10,
            "weights": "private",
            "models": {key: row for key in ("image", "ridge_joint", "prior_joint")},
        }
        (self.home / "weights.json").write_text(json.dumps(stats))
        self.assertEqual(self.data()["weighting"]["prior_joint"]["kappa"], 0.55)
        snap.write_text("previous")
        self.assertNotIn("weighting", self.data())
