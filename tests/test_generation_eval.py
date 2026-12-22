"""Offline checks for the first-result experiment. No model or socket required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from experiments.quality import generation_eval as ge


class GenerationEval(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_control_uses_every_caption_once_and_balances_positions(self):
        rows = [{"index": i, "caption": topic} for i, topic in enumerate(ge.TOPICS)]
        pairs = list(ge.pairings(rows))
        self.assertEqual(pairs, list(ge.pairings(rows)))
        self.assertCountEqual([other for _, other, _ in pairs], rows)
        self.assertTrue(all(original != other for original, other, _ in pairs))
        self.assertEqual(sum(side == "a" for _, _, side in pairs), len(rows) // 2)
        with self.assertRaises(ValueError):
            list(ge.pairings(rows[:1]))
        with self.assertRaises(ValueError):
            list(ge.pairings([rows[0], rows[0]]))

    def test_resume_keeps_failures_and_first_results(self):
        renderer = Mock(
            available=True, return_value=ge.flux_bridge.Rendered(b"result", b"bg")
        )
        with (
            patch.object(ge, "TOPICS", ("one", "two")),
            patch.object(ge.flux_bridge, "configured", return_value=renderer),
            patch.object(
                ge.meme_ideas,
                "draft",
                side_effect=[
                    {"prompt": "private scene", "caption": "private caption"},
                    RuntimeError(),
                ],
            ) as draft,
        ):
            ge.generate(self.root)
            ge.generate(self.root)
            rows = ge.completed(self.root)
            self.assertEqual([r["index"] for r in rows], [1])
            self.assertEqual(
                rows[0]["flux_prompt"],
                ge.flux_bridge.build_scene("private scene", "comic"),
            )
            self.assertEqual(draft.call_count, 2)
            renderer.assert_called_once()
            ge.ballot(self.root, rows)
            page = (self.root / "ballot.html").read_text()
            self.assertIn(ge.run_id(self.root, rows), page)
            self.assertNotIn("private scene", page)
            self.assertNotIn("private caption", page)
            self.assertNotIn("__MEMES_JSON__", page)
            (self.root / "01.png").unlink()
            with self.assertRaises(ValueError):
                ge.completed(self.root)

    def test_records_the_translated_scene_sent_to_flux(self):
        rendered = ge.flux_bridge.Rendered(b"result", b"bg", "A cat. Style.")
        with (
            patch.object(ge, "TOPICS", ("Кот",)),
            patch.object(
                ge.flux_bridge,
                "configured",
                return_value=Mock(available=True, return_value=rendered),
            ),
            patch.object(
                ge.meme_ideas, "draft", return_value={"prompt": "Кот", "caption": "Мяу"}
            ),
        ):
            ge.generate(self.root)
            (row,) = ge.completed(self.root)
            self.assertEqual(row["prompt"], "Кот")
            self.assertEqual(row["flux_prompt"], rendered.flux_prompt)

    def test_v2_difference_respects_original_side(self):
        key = [{"index": 1, "original": "a"}, {"index": 2, "original": "b"}]
        with (
            patch.object(ge, "controls", return_value=key),
            patch("src.mistral_mm.MistralEncoder") as encoder,
            patch("numpy.load") as weights,
        ):
            weights.return_value.__enter__.return_value = {
                "funny/mistral_image": np.array([1.0])
            }
            encoder.return_value.encode_images.return_value = np.array(
                [[3], [1], [4], [3]]
            )
            ge.diagnose(self.root, [])
        pairs = json.loads((self.root / "v2.json").read_text())
        self.assertEqual([p["original_minus_control"] for p in pairs], [2, -1])

    def test_strict_majority_and_separate_votes(self):
        paths = [self.root / f"{n}.json" for n in (1, 2)]
        for n, path in enumerate(paths):
            votes = [
                {"index": 1, "funny": True, "share": n == 1},
                {"index": 2, "funny": False, "share": False},
            ]
            ge.write(
                path,
                {"version": 1, "run": "batch", "votes": votes[::-1] if n else votes},
            )
        counts = ge.tally(paths, "batch", [1, 2])
        self.assertEqual(counts["participants"], 2)
        self.assertEqual(counts["majority"], {"funny": 1, "share": 0})
        self.assertEqual(counts["yes"][1], {"funny": 2, "share": 1})

    def test_rejects_mixed_incomplete_or_repeated_ballots(self):
        path = self.root / "export.json"
        vote = {"index": 1, "funny": True, "share": False}
        for votes in ([], [vote, vote], [dict(vote, index=2)], [dict(vote, funny=1)]):
            ge.write(path, {"version": 1, "run": "batch", "votes": votes})
            with self.assertRaises((ValueError, TypeError)):
                ge.tally([path], "batch", [1])
        ge.write(path, {"version": 1, "run": "batch", "votes": [vote]})
        with self.assertRaises(ValueError):
            ge.tally([path], "different", [1])
        with self.assertRaises(ValueError):
            ge.tally([path, path], "batch", [1])
