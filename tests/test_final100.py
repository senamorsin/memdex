"""Small offline fixtures for the final generation protocol."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from experiments.quality import final100_results as report
from experiments.quality import final100_review as review
from experiments.quality import final100_run as run
from experiments.quality.generation_eval import TOPICS
from experiments.quality.generation_study import FIRST, SECOND, THIRD


class FinalGeneration(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.row = run.plan()[0]
        self.row.update(
            status="done",
            caption="Один, два",
            prompt="Белый круг",
            candidate="A white circle",
            translated=True,
            flux_prompt=run.flux_bridge.build_scene("A white circle", "comic"),
            idea_s=5,
            translation_s=1,
            render_s=3,
            queue_s=1,
            total_s=10,
            llm=[{"task": "meme", "model": "Gemma"}],
            worker="primary",
        )
        for task, suffix, color in (("final", "", "blue"), ("flux", "-bg", "white")):
            buf = io.BytesIO()
            Image.new("RGB", (768, 768), color).save(buf, "PNG")
            self.row[task + "_sha256"] = hashlib.sha256(buf.getvalue()).hexdigest()
            run.store(self.root / f"001{suffix}.png", buf.getvalue())
        run.store(self.root / "001.json", self.row)

    def test_strata_are_new_and_have_ordered_backups(self):
        plan = run.plan()
        self.assertEqual(len(plan), 125)
        self.assertEqual(len({r["topic"] for r in plan}), len(plan))
        self.assertFalse(
            {r["topic"] for r in plan}.intersection(FIRST + SECOND + THIRD + TOPICS)
        )
        self.assertTrue(all(r["reserve"] == (r["index"] > 100) for r in plan))
        for group in run.GROUPS:
            self.assertEqual(sum(r["group"] == group for r in plan[:100]), 20)

    def vote(self, card, score):
        return {
            "index": card["index"],
            "input": card["input"],
            "result": {"evidence": "Есть видимый круг.", "score": score},
        }

    def test_independent_inputs_order_and_immutable_votes(self):
        self.assertEqual(review.available(self.root, "final", 1), [])
        for task, hidden, required in (
            ("idea", {"image", "flux_prompt"}, {"topic", "prompt", "caption"}),
            ("final", {"prompt", "caption", "flux_prompt"}, {"topic", "image"}),
            ("flux", {"topic", "caption", "flux_prompt"}, {"prompt", "image"}),
        ):
            (card,) = review.available(self.root, task, 1)
            self.assertTrue(required <= set(card))
            self.assertFalse(hidden.intersection(card))
            for invalid in [True, 3, -1]:
                with self.assertRaises(ValueError):
                    review.commit(self.root, task, [self.vote(card, invalid)])
            vote = self.vote(card, 2)
            review.commit(self.root, task, [vote])
            with self.assertRaises(FileExistsError):
                review.commit(self.root, task, [vote])
            self.assertFalse(review.available(self.root, task, 1))
        report.check_completed(self.root, self.row)
        self.assertEqual(len(self.row["scores"]), 3)
        (self.root / "001-bg.png").write_bytes((self.root / "001.png").read_bytes())
        with self.assertRaises(ValueError):
            report.check_completed(self.root, self.row)

    def test_modified_stimulus_and_unfinished_record_are_rejected(self):
        (card,) = review.available(self.root, "idea", 1)
        run.store(self.root / "001.json", dict(self.row, topic="Новая тема"))
        with self.assertRaises(ValueError):
            review.commit(self.root, "idea", [self.vote(card, 1)])
        run.store(self.root / "001.json", dict(self.row, status="rendering"))
        self.assertEqual(review.available(self.root, "idea", 1), [])
        run.store(
            self.root / "manifest.json",
            {"revision": run.REVISION, "topics": run.plan()},
        )
        with self.assertRaises(ValueError):
            report.read(self.root)

    def test_failures_have_no_quality_vote_and_stay_in_csv(self):
        meta = {
            "revision": run.REVISION,
            "started": "2026-12-22T01:00:00+00:00",
            "finished": "2026-12-22T02:00:00+00:00",
        }
        rows = []
        for i, group in enumerate(run.GROUPS):
            scores = {
                t: {"score": s, "evidence": "Текст, с запятой."}
                for t, s in zip(review.BLOCKS, (2, i % 3, 1), strict=True)
            }
            rows.append(
                dict(self.row, index=i + 1, group=group, scores=scores, reserve=i == 4)
            )
        rows.append(
            dict(
                self.row,
                index=6,
                status="failed",
                error="render/screened",
                caption="=1+1",
            )
        )
        result = report.summarize(meta, rows)
        self.assertEqual(result["all_completed"]["pooled"]["maximum"], 30)
        self.assertEqual(
            result["all_completed"]["by_task"]["final"]["counts_0_1_2"], [2, 2, 1]
        )
        self.assertEqual(result["original_successes_only"]["n"], 4)
        self.assertEqual(result["failure_counts"], {"render/screened": 1})
        self.assertEqual(result["completed_per_hour"], 5)
        self.assertEqual(result["latency_seconds_completed"]["render_s"]["n"], 5)
        self.assertEqual(result["idea_to_final_0_1_2"][2], [2, 2, 1])
        out = self.root / "rows.csv"
        report.export_csv(out, rows)
        with out.open(encoding="utf-8-sig", newline="") as stream:
            saved = list(csv.DictReader(stream))
        self.assertEqual(len(saved), 6)
        self.assertEqual(saved[0]["final_score"], "0")
        self.assertEqual(saved[-1]["final_score"], "")
        self.assertEqual(saved[-1]["caption"], "'=1+1")
        self.assertEqual(saved[0]["flux_evidence"], "Текст, с запятой.")

    def test_p95_uses_nearest_rank(self):
        times = report.seconds(range(100, 0, -1))
        self.assertEqual((times["p50"], times["p95"]), (50.5, 95))

    def test_text_diagnostic_is_optional_and_bound_to_the_actual_pair(self):
        report.check_translations(self.root, [self.row])
        self.assertNotIn("translation_label", self.row)
        folder = self.root / "translation"
        folder.mkdir()
        pair = [1, self.row["prompt"], self.row["candidate"]]
        run.store(
            folder / "001.json",
            {
                "index": 1,
                "input": hashlib.sha256(json.dumps(pair).encode()).hexdigest(),
                "label": "equivalent",
                "evidence": "Цвет и форма совпадают.",
            },
        )
        report.check_translations(self.root, [self.row])
        self.assertEqual(self.row["translation_label"], "equivalent")
        for update in ({"candidate": "A red circle"}, {"translated": False}):
            with self.assertRaises(ValueError):
                report.check_translations(self.root, [dict(self.row, **update)])

    def test_worker_submission_reuses_translated_scene(self):
        row = run.plan()[0]
        with (
            patch.object(run, "ROOT", self.root),
            patch.object(
                run.meme_ideas,
                "draft",
                return_value={"prompt": "Белый круг", "caption": "Круглый год"},
            ),
            patch.object(
                run.generation_translation, "translate", return_value="A white circle"
            ) as translator,
            patch.object(run, "yield_to_site"),
            patch.object(run, "elapsed", return_value=1),
            patch.object(run.flux_bridge, "Screen"),
            patch.object(run.flux_bridge.Flux, "_render") as post,
            patch.object(run.flux_bridge, "_label"),
            patch.object(run.flux_bridge, "font_path", return_value="unused.ttf"),
        ):
            renderer = run.flux_bridge.Flux("mock.sock", translate=True)
            self.addCleanup(renderer.close)
            post.return_value.content = (self.root / "001-bg.png").read_bytes()
            self.assertTrue(run.draft(row))
            run.render(row, renderer, "primary", 0)
            translator.assert_called_once_with("Белый круг")
            post.assert_called_once_with(self.row["flux_prompt"], [])
            self.assertEqual(row["total_s"], 4)
            self.assertTrue(row["translated"])
