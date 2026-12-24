"""Scene translation and the FLUX boundary without model servers or a GPU."""

import io
import os
import unittest
from unittest.mock import Mock, patch

import httpx
from PIL import Image

from src import local_llm
from src.flux_bridge import MODERATION_ERROR, Flux, build_scene, configured
from src.generation_translation import DraftTranslations, PreparedScene, translate


class TranslationTests(unittest.TestCase):
    def test_expired_or_stalled_preview_never_delays_generation_again(self):
        drafts = DraftTranslations()
        with patch("src.generation_translation.translate", return_value="A cat"):
            drafts.prepare(1, "Кот")
            job = drafts.drafts[1]
            self.assertTrue(job.ready.wait(1))
            job.started -= 121
            self.assertIsNone(drafts.take(1, "Кот"))
        job = PreparedScene("Кот")
        job.started -= 13
        self.assertEqual(job.result(), "Кот")

    def test_at_most_one_speculative_translation_and_bounded_lifetime(self):
        drafts = DraftTranslations()
        with patch("src.generation_translation.threading.Thread.start"):
            drafts.prepare(1, "Кот")
            drafts.prepare(2, "Пёс")
            self.assertIsNone(drafts.take(2, "Пёс"))
            self.assertEqual(drafts.take(1, "Кот").prompt, "Кот")
            for uid in range(20):
                drafts.active.set()
                drafts.prepare(uid, "Кот")
            self.assertEqual(len(drafts.drafts), 16)
            drafts.drafts[19].started -= 121
            drafts.expire()
            self.assertNotIn(19, drafts.drafts)
            drafts.expire(all_drafts=True)
            self.assertFalse(drafts.drafts)

    def test_site_defaults_to_translation_and_can_disable_it(self):
        with (
            patch.dict(os.environ, MEMDEX_FLUX_SOCKET="local.sock"),
            patch("src.flux_bridge.Flux") as renderer,
        ):
            os.environ.pop("MEMDEX_FLUX_TRANSLATE", None)
            configured()
            self.assertIs(renderer.call_args.kwargs["translate"], True)
            os.environ["MEMDEX_FLUX_TRANSLATE"] = "0"
            configured()
            self.assertIs(renderer.call_args.kwargs["translate"], False)

    @patch("src.local_llm.complete")
    def test_only_cyrillic_scenes_use_the_local_translator(self, complete):
        english = "A cat sits on the left beside 3 oranges"
        self.assertEqual(translate(english), english)
        complete.assert_not_called()
        complete.return_value = {"scene": english}
        self.assertEqual(translate("Слева сидит кот рядом с 3 апельсинами"), english)
        complete.assert_called_once()
        options = complete.call_args.kwargs
        self.assertIs(options["creative"], True)
        self.assertIs(options["allow_fallback"], False)
        self.assertEqual(options["temperature"], 0)
        self.assertTrue(0 < options["timeout"] < float("inf"))
        self.assertEqual(options["schema"]["required"], ["scene"])

    @patch.dict(os.environ, MEMDEX_LLM_SOCKET_DIR="")
    @patch("src.local_llm.httpx.post", side_effect=httpx.ConnectError("offline"))
    def test_unavailable_translator_does_not_try_a_second_model(self, post):
        self.assertEqual(translate("Лиса на диване"), "Лиса на диване")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], local_llm.GEMMA)

    @patch("src.local_llm.complete")
    def test_invalid_or_lossy_results_keep_the_original_scene(self, complete):
        for scene, response in (
            ("Кот читает", RuntimeError("offline")),
            ("Кот читает", None),
            ("Кот читает", []),
            ("Кот читает", {}),
            ("Кот читает", {"scene": 2}),
            ("Кот читает", {"scene": "A cat reads", "caption": "Extra"}),
            ("Кот читает", {"scene": "  "}),
            ("Кот читает", {"scene": "Кот читает книгу"}),
            ("Кот читает", {"scene": "A cat reads " * 51}),
            ("Кот с USB", {"scene": "A cat with a cable"}),
            ("На столе 12 чашек", {"scene": "Cups on a table"}),
            ("На столе 12 чашек", {"scene": "2 cups on a table"}),
            ("Кот слева", {"scene": "A cat on the right"}),
            ("Кот справа", {"scene": "A sitting cat"}),
            ("Кот слева, пёс справа", {"scene": "Cat right, dog left"}),
        ):
            with self.subTest(scene=scene, response=response):
                complete.side_effect = [response]
                self.assertEqual(translate(scene), scene)


def image_bytes(fmt):
    buf = io.BytesIO()
    Image.new("RGB", (768, 768)).save(buf, fmt)
    return buf.getvalue()


@patch("src.local_llm.complete")
class TranslationBridgeTests(unittest.TestCase):
    def setUp(self):
        with (
            patch("src.flux_bridge.font_path", return_value="unused.ttf"),
            patch("src.flux_bridge.Screen"),
        ):
            self.flux = Flux("unused.sock", translate=True)
        self.addCleanup(self.flux.close)
        self.flux._render = Mock(return_value=Mock(content=image_bytes("PNG")))

    def test_prepared_scene_is_rechecked_without_calling_the_model_twice(
        self, complete
    ):
        for translated, expected in (("A cat", "A cat"), ("A deepfake", "Кот")):
            job = PreparedScene("Кот")
            job.scene = translated
            job.ready.set()
            result = self.flux("Кот", "", "comic", prepared=job)
            self.assertEqual(result.flux_prompt, build_scene(expected, "comic"))
        complete.assert_not_called()

    def test_only_scene_is_translated_and_worker_prompt_is_recorded(self, complete):
        complete.return_value = {"scene": "A cat carries a basket"}
        with patch("src.flux_bridge._label") as label:
            result = self.flux(
                "Кот несёт корзину",
                "Без сдачи",
                "custom",
                custom_style="Акварель",
                topic="За покупками",
            )
        complete.assert_called_once()
        self.assertEqual(complete.call_args.args[1], "Кот несёт корзину")
        self.assertEqual(label.call_args.args[1], "Без сдачи")
        expected = build_scene("A cat carries a basket", "custom", "Акварель")
        self.flux._render.assert_called_once_with(expected, [])
        self.assertEqual(result.flux_prompt, expected)

    def test_moderation_precedes_translation_and_checks_its_output(self, complete):
        with self.assertRaisesRegex(ValueError, MODERATION_ERROR):
            self.flux("Кот читает", "deepfake", "photo")
        with self.assertRaisesRegex(ValueError, MODERATION_ERROR):
            self.flux("Кот в deepfake", "", "photo")
        complete.assert_not_called()
        self.flux._render.assert_not_called()
        complete.return_value = {"scene": "A deepfake of a cat reading a book"}
        result = self.flux("Кот читает", "", "photo")
        expected = build_scene("Кот читает", "photo")
        self.flux._render.assert_called_once_with(expected, [])
        self.assertEqual(result.flux_prompt, expected)

    def test_reference_and_sokolov_paths_skip_scene_translation(self, complete):
        self.flux("Кот в парке", "", "comic", reference=image_bytes("JPEG"))
        with (
            patch("src.generation_references.face_portrait", return_value=b"face"),
            patch("src.generation_poses.directions", return_value=("", False)),
        ):
            self.flux("Преподаватель в парке", "", "photo", topic="Соколов")
        complete.assert_not_called()
