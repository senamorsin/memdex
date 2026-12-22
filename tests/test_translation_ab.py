"""Reproduce the two-language comparison without calling a model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from experiments.quality import translation_ab as ab
from src import flux_bridge

RU = "Ворон прячет ключи"
EN = "A raven hides keys"
SEED = 2026122205


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.row = {
            "index": 5,
            "caption": "До весны",
            "prompt": RU,
            "style": "comic",
            "flux_prompt": flux_bridge.build_scene(RU, "comic"),
        }
        self.calls = []
        self.supported = self.ack = True

        def handle(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"supports_seed": self.supported})
            self.assertEqual(request.url.path, "/render")
            body = json.loads(request.content)
            self.calls.append(body)
            seed = str(body["seed"])
            headers = {"X-Memdex-Seed": seed} if self.ack else {}
            return httpx.Response(200, headers=headers, content=seed.encode())

        client = self.enterContext(
            httpx.Client(transport=httpx.MockTransport(handle), base_url="http://local")
        )
        self.renderer = Mock(clients=[client])
        self.translate = self.enterContext(
            patch.object(ab.generation_translation, "translate", return_value=EN)
        )
        self.compose = self.enterContext(
            patch.object(
                flux_bridge,
                "compose",
                return_value=flux_bridge.Rendered(b"caption", b"raw"),
            )
        )
        self.enterContext(patch.object(ab, "yield_to_site"))

    def run_pair(self):
        ab.render_pair(self.renderer, self.folder, self.row)

    def test_only_the_language_varies_and_resume_reuses_the_pair(self):
        self.run_pair()
        self.run_pair()
        self.assertCountEqual(
            self.calls,
            [
                {"seed": SEED, "prompt": flux_bridge.build_scene(text, "comic")}
                for text in (RU, EN)
            ],
        )
        self.translate.assert_called_once_with(RU)
        self.assertEqual(
            [call.args[1] for call in self.compose.call_args_list], ["До весны"] * 2
        )
        for lang in ("ru", "en"):
            self.assertEqual((self.folder / f"05-{lang}.png").read_bytes(), b"caption")
            self.assertEqual((self.folder / f"05-{lang}-bg.png").read_bytes(), b"raw")

    def test_no_pair_if_worker_cannot_confirm_seed(self):
        for self.supported, self.ack in ((False, False), (True, False)):
            with self.assertRaises(RuntimeError):
                self.run_pair()
            self.assertFalse(list(self.folder.glob("*.png")))
        self.assertEqual(len(self.calls), 1)

    def test_rejection_discards_both_images_and_retries_only_once(self):
        ok = flux_bridge.Rendered(b"first", b"old")
        rejected = ValueError(flux_bridge.MODERATION_ERROR)
        new = flux_bridge.Rendered(b"new", b"pass")
        self.compose.side_effect = [ok, rejected, new, new]
        self.run_pair()
        self.assertEqual([r["seed"] for r in self.calls], [SEED] * 2 + [SEED + 100] * 2)
        self.assertEqual((self.folder / "05-ru.png").read_bytes(), b"new")
        self.assertEqual((self.folder / "05-en.png").read_bytes(), b"new")

    def test_no_retry_loop_after_two_rejections(self):
        self.compose.side_effect = ValueError(flux_bridge.MODERATION_ERROR)
        self.run_pair()
        self.run_pair()
        self.assertFalse(list(self.folder.glob("*.png")))
        self.assertEqual([r["seed"] for r in self.calls], [SEED, SEED + 100])

    def test_no_render_for_an_untranslated_scene_or_mismatched_study(self):
        self.translate.return_value = RU
        self.run_pair()
        self.row.update(
            prompt="Другая сцена",
            flux_prompt=flux_bridge.build_scene("Другая сцена", "comic"),
        )
        with self.assertRaises(ValueError):
            self.run_pair()
        self.assertFalse(self.calls)
