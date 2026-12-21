"""Private scene transport, captions and screening without a GPU or a network."""

import io
import os
import unittest
from unittest.mock import Mock, patch

import httpx
import numpy as np
from PIL import Image, ImageChops

from src.flux_bridge import (
    MODERATION_ERROR,
    Flux,
    Screen,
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
