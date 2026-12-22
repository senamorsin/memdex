"""Offline checks for content isolation, validation and cached scoring."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from experiments.quality import generation_alignment as ga


class GenerationAlignment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "alignment").mkdir()
        (self.root / "01.png").write_bytes(b"finished")
        (self.root / "01-bg.png").write_bytes(b"background")
        self.row = {
            "index": 1,
            "topic": "my-topic",
            "style": "comic",
            "prompt": "my-scene",
            "caption": "my-caption",
        }

    def payload(self, task):
        content = ga.request(self.root, self.row, task)["messages"][1]["content"]
        return json.loads(content[-1]["text"]), [
            c["image_url"]["url"] for c in content[:-1]
        ]

    def test_idea_uses_text_only(self):
        (self.root / "01.png").unlink()
        (self.root / "01-bg.png").unlink()
        self.assertEqual(
            self.payload("idea"),
            ({"тема": "my-topic", "сцена": "my-scene", "подпись": "my-caption"}, []),
        )

    def test_flux_never_sees_topic_or_caption(self):
        data, images = self.payload("flux")
        self.assertEqual(data, {"заказ": ga.build_scene("my-scene", "comic")})
        self.assertEqual(images, ["data:image/png;base64,YmFja2dyb3VuZA=="])
        self.row["flux_prompt"] = "archived prompt"
        self.assertEqual(self.payload("flux")[0], {"заказ": "archived prompt"})
        (self.root / "01-bg.png").unlink()
        with self.assertRaises(FileNotFoundError):
            self.payload("flux")

    def test_final_only_sees_topic_and_captioned_image(self):
        self.assertEqual(
            self.payload("final"),
            ({"тема": "my-topic"}, ["data:image/png;base64,ZmluaXNoZWQ="]),
        )
        self.row["topic"] = "Первая пара"
        self.assertIn("университете", self.payload("final")[0]["значение"])

    def test_invalid_answers_do_not_turn_into_misses(self):
        for result in (
            None,
            {},
            {"score": 0, "evidence": " "},
            {"score": 3, "evidence": "x"},
            {"score": True, "evidence": "x"},
            {"score": "1", "evidence": "x"},
        ):
            with self.subTest(result=result), self.assertRaises(ValueError):
                ga.validate(result)

    def test_cache_depends_on_actual_inputs(self):
        client = Mock()
        result = {"score": 1, "evidence": "Объект есть, действие потеряно"}
        client.post.return_value.raise_for_status.return_value.json.return_value = {
            "choices": [{"message": {"content": json.dumps(result)}}]
        }

        def inspect_flux():
            return ga.review(client, self.root, self.row, "flux")

        self.assertEqual(inspect_flux(), result)
        self.row["topic"] = "changed"
        self.row["caption"] = "unrelated"
        self.assertEqual(inspect_flux(), result)
        client.post.assert_called_once()
        (self.root / "01-bg.png").write_bytes(b"new")
        inspect_flux()
        self.row["prompt"] = "another scene"
        inspect_flux()
        self.assertEqual(client.post.call_count, 3)
