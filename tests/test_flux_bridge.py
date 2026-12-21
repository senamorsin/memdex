"""Private scene transport, captions and screening without a GPU or a network."""

import base64
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import numpy as np
from PIL import Image, ImageChops

from src import generation_references as refs
from src.flux_bridge import (
    MODERATION_ERROR,
    Flux,
    Screen,
    build_scene,
    compose,
    configured,
    validate_prompt,
)
from src.lama import font_path


def png(size=768):
    buf = io.BytesIO()
    Image.new("RGB", (size, size), "#ba9d5a").save(buf, "PNG")
    return buf.getvalue()


class FluxTests(unittest.TestCase):
    def workers(self, primary, fallback):
        transports = {
            "main.sock": httpx.MockTransport(primary),
            "spare.sock": httpx.MockTransport(fallback),
        }
        with (
            patch.dict(
                os.environ,
                MEMDEX_FLUX_SOCKET="main.sock",
                MEMDEX_FLUX_FALLBACK_SOCKET="spare.sock",
            ),
            patch("src.flux_bridge.font_path", return_value="unused.ttf"),
            patch("src.flux_bridge.Screen"),
            patch(
                "src.flux_bridge.httpx.HTTPTransport",
                side_effect=lambda uds: transports[uds],
            ),
        ):
            flux = configured()
        self.addCleanup(flux.close)
        return flux

    def test_fallback_is_cached_until_primary_recovers(self):
        image = png()

        def healthy():
            return httpx.Response(200, json={"size": 768, "available": True})

        primary = Mock(
            side_effect=[
                httpx.Response(200, json={"size": 768, "available": False}),
                healthy(),
                httpx.Response(200, content=image),
            ]
        )
        fallback = Mock(side_effect=[healthy(), httpx.Response(200, content=image)])
        flux = self.workers(primary, fallback)
        self.assertTrue(flux.available)
        self.assertTrue(flux.available)
        self.assertIsNotNone(flux("Кот на стуле", "", "comic").png)
        self.assertEqual(primary.call_count, 1)
        self.assertEqual(fallback.call_count, 2)
        flux.until = 0
        self.assertTrue(flux.available)
        self.assertIsNotNone(flux("Кот на стуле", "", "comic").png)
        self.assertEqual(primary.call_count, 3)
        self.assertEqual(fallback.call_count, 2)
        self.assertEqual(flux.screen.call_count, 2)
        flux.close()
        self.assertTrue(all(client.is_closed for client in flux.clients))

    def test_both_workers_unavailable(self):
        primary = Mock(side_effect=httpx.ConnectError("unavailable"))
        fallback = Mock(
            return_value=httpx.Response(200, json={"size": 512, "available": True})
        )
        flux = self.workers(primary, fallback)
        self.assertFalse(flux.available)
        with self.assertRaises(httpx.ConnectError):
            flux("Кот на стуле", "", "comic")
        for handler in (primary, fallback):
            self.assertEqual(handler.call_count, 1)
            self.assertEqual(handler.call_args.args[0].url.path, "/health")

    def test_fallback_retries_only_before_inference(self):
        for error, retry in (
            (httpx.ConnectError("disconnected"), True),
            (httpx.ConnectTimeout("unreachable"), True),
            (httpx.Response(429), True),
            (httpx.ReadTimeout("response lost"), False),
            (httpx.Response(503), False),
        ):
            with self.subTest(error=error):
                ready = {"size": 768, "available": True}
                primary = Mock(side_effect=[httpx.Response(200, json=ready), error])
                fallback = Mock(
                    side_effect=[
                        httpx.Response(200, json=ready),
                        httpx.Response(200, content=png()),
                    ]
                )
                flux = self.workers(primary, fallback)
                if retry:
                    flux("Кот на стуле", "", "comic")
                    self.assertEqual(fallback.call_count, 2)
                    self.assertEqual(
                        primary.call_args.args[0].content,
                        fallback.call_args.args[0].content,
                    )
                    flux.screen.assert_called_once()
                else:
                    with self.assertRaises(httpx.HTTPError):
                        flux("Кот на стуле", "", "comic")
                    fallback.assert_not_called()
                    flux.screen.assert_not_called()
                self.assertEqual(primary.call_count, 2)

    def test_validate_prompt_and_caption(self):
        validate_prompt("Кот несёт ноутбук", "Вопросов нет?")
        for text in (
            "Nudity",
            "только для взрослых",
            "кошка без одежды",
            "Эротика",
            "n\u200bude",
        ):
            for args in ((text, ""), ("Пёс с книгой", text)):
                with self.assertRaisesRegex(ValueError, MODERATION_ERROR):
                    validate_prompt(*args)

    def test_fail_closed_on_unexpected_result(self):
        for bad in (b"", png(128), b"bad"):
            with self.assertRaises((ValueError, OSError)):
                compose(bad, "", Mock(), None)
        screen = Screen.__new__(Screen)
        screen.model = Mock()
        screen.entry = "input"
        image = Image.new("RGB", (768, 768), "blue")
        for values in (
            [0, 0, 0, 0, 1],
            [1, 1, 1, 0, 0],
            [1, 0],
            [0, 0, float("nan"), 0, 0],
        ):
            screen.model.run.return_value = [np.array([values])]
            with self.assertRaisesRegex(ValueError, MODERATION_ERROR):
                screen(image)
        screen.model.run.return_value = [np.array([[0, 0, 1, 0, 0]])]
        screen(image)

    @unittest.skipUnless(font_path(), "No Cyrillic font installed")
    def test_lowres_compresses_caption_and_picture_together(self):
        source = Image.linear_gradient("L").resize((768, 768)).convert("RGB")
        # A sharp stripe should soften in the uncaptioned download, too.
        source.paste("#602e20", (303, 120, 310, 750))
        raw = io.BytesIO()
        source.save(raw, "PNG")
        data = raw.getvalue()
        screen = Mock()
        title = "Скинь оригинал\nЭто и есть оригинал"
        result = compose(data, title, screen, font_path(), lowres=True)
        screen.assert_called_once()
        self.assertEqual(screen.call_args.args[0].size, (768, 768))
        plain = compose(data, "", Mock(), font_path(), lowres=True)
        self.assertIsNone(plain.background)
        self.assertEqual(plain.png, result.background)
        normal = compose(data, title, Mock(), font_path())
        with (
            Image.open(io.BytesIO(result.png)) as meme,
            Image.open(io.BytesIO(result.background)) as background,
            Image.open(io.BytesIO(normal.background)) as regular,
        ):
            self.assertEqual(meme.size, (768, 768))
            self.assertEqual(meme.format, "PNG")
            self.assertIsNone(ImageChops.difference(regular, source).getbbox())
            self.assertIsNotNone(ImageChops.difference(background, source).getbbox())
            # A sharp text layer added after compression breaks the pixel grid.
            for image in (meme, background):
                pixels = np.asarray(image)
                expected = pixels[::3, ::3].repeat(3, axis=0).repeat(3, axis=1)
                np.testing.assert_array_equal(pixels, expected)
            delta = ImageChops.difference(meme, background)
            self.assertIsNotNone(delta.crop((0, 0, 768, 230)).getbbox())
            self.assertIsNone(delta.crop((0, 300, 768, 468)).getbbox())
            self.assertIsNotNone(delta.crop((0, 538, 768, 768)).getbbox())

    @unittest.skipUnless(font_path(), "No Cyrillic font installed")
    def test_private_request_and_separate_cyrillic_overlay(self):
        calls = []

        def handler(request):
            calls.append(request)
            if request.url.path == "/health":
                return httpx.Response(200, json={"size": 768, "available": True})
            return httpx.Response(200, content=png())

        client = httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://localhost"
        )
        with (
            patch("src.flux_bridge.Screen") as screen,
            patch("src.flux_bridge.httpx.Client", return_value=client),
        ):
            flux = Flux("test.sock")
        self.addCleanup(flux.close)
        self.assertTrue(flux.available)
        self.assertTrue(flux.available)
        caption = "Сессия близко\nЗащита завтра"
        pair = flux("Кот на стуле", caption, "comic")
        self.assertEqual(len(calls), 2)
        self.assertIn("Кот на стуле", calls[1].content.decode())
        self.assertNotIn("Защита", calls[1].content.decode())
        screen.return_value.assert_called_once()
        with (
            Image.open(io.BytesIO(pair.png)) as meme,
            Image.open(io.BytesIO(pair.background)) as scene,
        ):
            self.assertIn("AI-generated", meme.info["Software"])
            diff = ImageChops.difference(meme, scene)
            self.assertTrue(diff.crop((0, 0, 768, 242)).getbbox())
            self.assertFalse(diff.crop((0, 250, 768, 518)).getbbox())
            self.assertTrue(diff.crop((0, 526, 768, 768)).getbbox())
        self.assertIsNone(flux("Кот", "", "photo").background)
        with self.assertRaisesRegex(ValueError, MODERATION_ERROR):
            flux("nude", "", "comic")
        self.assertEqual(len(calls), 3)

    def test_reference_upload_is_bounded_and_exif_is_removed(self):
        source = io.BytesIO()
        exif = Image.Exif()
        exif[0x010E] = "private"
        Image.new("RGB", (72, 96), "orange").save(source, "JPEG", exif=exif)
        converted = refs.decode_upload(base64.b64encode(source.getvalue()).decode())
        self.assertNotIn(b"private", converted)
        with Image.open(io.BytesIO(converted)) as image:
            self.assertEqual(image.size, (72, 96))
            self.assertEqual(image.format, "JPEG")
        for invalid in (
            "!",
            "A" * (refs.MAX_BASE64 + 1),
            base64.b64encode(png(1025)).decode(),
        ):
            with self.assertRaises(ValueError):
                refs.decode_upload(invalid)

    def test_portrait_has_a_fixed_digest_and_a_word_boundary(self):
        for text in (
            "Соколов!",
            "я у Соколова",
            "К СОКОЛОВУ",
            "Соколовым",
            "о соколове",
        ):
            self.assertTrue(refs.mentions_sokolov("пара", text))
        for text in ("Соколовский", "Новосоколов", "сокол", "Соколовы"):
            self.assertFalse(refs.mentions_sokolov(text))
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / "wrong.jpg"
            wrong.write_bytes(b"unexpected photo")
            with (
                patch.object(refs, "PORTRAIT_FILE", wrong),
                self.assertRaises(ValueError),
            ):
                refs.portrait.__wrapped__()

    def test_new_portrait_ignores_old_avatar_and_can_be_reused_offline(self):
        current = b"new portrait"
        response = httpx.Response(
            200, content=current, request=httpx.Request("GET", refs.PORTRAIT_URL)
        )
        self.assertIn(refs.PORTRAIT_SHA256[:12], refs.PORTRAIT_FILE.name)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sokolov.jpg").write_bytes(b"old avatar")
            with (
                patch.object(
                    refs, "PORTRAIT_FILE", Path(tmp) / refs.PORTRAIT_FILE.name
                ),
                patch.object(
                    refs, "PORTRAIT_SHA256", hashlib.sha256(current).hexdigest()
                ),
                patch.object(
                    httpx, "stream", return_value=nullcontext(response)
                ) as get,
            ):
                # Bypass the process cache to simulate a web service restart.
                self.assertEqual(refs.portrait.__wrapped__(), current)
                self.assertEqual(refs.portrait.__wrapped__(), current)
                get.assert_called_once()

    def test_both_images_reach_only_a_capable_worker(self):
        primary = Mock(
            return_value=httpx.Response(200, json={"size": 768, "available": True})
        )
        secondary = Mock(
            side_effect=[
                httpx.Response(
                    200, json={"size": 768, "available": True, "max_images": 2}
                ),
                httpx.Response(200, content=png()),
            ]
        )
        flux = self.workers(primary, secondary)
        photo = refs.decode_upload(base64.b64encode(png(128)).decode())
        with patch.object(refs, "portrait", return_value=b"portrait") as portrait:
            flux(
                "Преподаватель читает лекцию",
                "",
                "comic",
                topic="Соколов",
                reference=photo,
            )
        portrait.assert_called_once()
        primary.assert_called_once()
        self.assertEqual(primary.call_args.args[0].url.path, "/health")
        body = json.loads(secondary.call_args.args[0].content)
        self.assertEqual(
            [base64.b64decode(v) for v in body["images"]], [b"portrait", photo]
        )
        self.assertIn("Evgeny Sokolov", body["prompt"])
        self.assertNotIn("family", body["prompt"])
        self.assertEqual(flux.screen.call_count, 2)

    def test_screen_rejects_upload_before_contacting_worker(self):
        first, second = Mock(), Mock()
        flux = self.workers(first, second)
        flux.screen.side_effect = ValueError(MODERATION_ERROR)
        photo = refs.decode_upload(base64.b64encode(png(128)).decode())
        with self.assertRaises(ValueError):
            flux("Кот читает", "", "photo", reference=photo)
        first.assert_not_called()
        second.assert_not_called()

    def test_neutral_and_custom_style_do_not_inherit_presets(self):
        prompt = "Кот читает"
        neutral = build_scene(prompt, "custom")
        self.assertTrue(neutral.startswith(prompt))
        self.assertNotIn("Visual style", neutral)
        self.assertIn("Мозаика", build_scene(prompt, "custom", "Мозаика"))
        self.assertNotIn("family", build_scene(prompt, "comic"))

    @unittest.skipUnless(font_path(), "No Cyrillic font installed")
    def test_strength_degrades_both_caption_and_background(self):
        source = Image.new("RGB", (768, 768), "#a5b581")
        for x in range(0, 768, 8):
            source.paste("black", (x, 230, x + 3, 540))
        data = io.BytesIO()
        source.save(data, format="PNG")

        def encoded(strength):
            return compose(
                data.getvalue(),
                "Сессия близко",
                Mock(),
                font_path(),
                lowres=True,
                strength=strength,
            )

        mild, harsh = encoded(1), encoded(100)
        for field, box in (
            ("png", (0, 560, 768, 768)),
            ("background", (0, 300, 768, 450)),
        ):
            with (
                Image.open(io.BytesIO(getattr(mild, field))) as a,
                Image.open(io.BytesIO(getattr(harsh, field))) as b,
            ):
                self.assertIsNotNone(ImageChops.difference(a, b).crop(box).getbbox())
                self.assertGreater(
                    np.asarray(a.crop(box)).std(), np.asarray(b.crop(box)).std()
                )
