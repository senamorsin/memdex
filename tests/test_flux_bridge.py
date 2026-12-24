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
    CapacityTimeout,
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


def health(**fields):
    return httpx.Response(200, json={"size": 768, "available": True, **fields})


def methods(handler):
    return [request.args[0].method for request in handler.call_args_list]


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
                MEMDEX_FLUX_TRANSLATE="0",  # No LLM I/O in transport timing tests.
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

    def test_slow_reserve_can_answer_within_shared_health_budget(self):
        with patch("src.flux_bridge.time.monotonic", return_value=0) as clock:

            def slow_primary(request):
                self.assertEqual(request.extensions["timeout"]["read"], 2)
                clock.return_value = 2
                raise httpx.ReadTimeout("primary stalled")

            def slow_reserve(request):
                self.assertEqual(request.extensions["timeout"]["read"], 4)
                clock.return_value = 5
                return health(max_images=2)

            primary = Mock(side_effect=slow_primary)
            reserve = Mock(side_effect=slow_reserve)
            flux = self.workers(primary, reserve)
            self.assertTrue(flux.available)
            self.assertTrue(flux.available)
            self.assertIs(flux.active, flux.clients[1])
            self.assertEqual(methods(primary) + methods(reserve), ["GET", "GET"])

    def test_absent_primary_leaves_full_health_budget_for_reserve(self):
        primary = Mock(side_effect=httpx.ConnectError("no tunnel"))
        reserve = Mock(return_value=health(max_images=2))
        flux = self.workers(primary, reserve)
        with patch("src.flux_bridge.time.monotonic", return_value=0):
            self.assertIs(flux._route(2), flux.clients[1])
        self.assertEqual(reserve.call_args.args[0].extensions["timeout"]["read"], 6)

    def test_brief_disconnect_confirmed_by_short_get_only(self):
        primary = Mock(side_effect=[health(), httpx.ConnectError("lost"), health()])
        reserve = Mock(return_value=health(available=False))
        flux = self.workers(primary, reserve)
        with (
            patch.object(flux.stopping, "wait", return_value=False) as wait,
            patch("src.flux_bridge.time.monotonic", return_value=0) as clock,
            self.assertNoLogs("src.flux_bridge", "WARNING"),
        ):
            self.assertTrue(flux.available)
            clock.return_value = 4
            self.assertTrue(flux.available)
            self.assertTrue(flux.available)
        wait.assert_called_once_with(0.25)
        self.assertEqual(primary.call_count, 3)
        self.assertEqual(primary.call_args.args[0].extensions["timeout"]["read"], 0.25)
        reserve.assert_called_once()
        self.assertEqual(methods(primary) + methods(reserve), ["GET"] * 4)

    def test_negative_cache_short_once_then_backoff_and_log_transitions_only(self):
        failures = [httpx.ConnectError("secret") for _ in range(3)]
        primary = Mock(side_effect=[health(), *failures, health()])
        reserve = Mock(side_effect=httpx.ConnectError("secret"))
        flux = self.workers(primary, reserve)
        with (
            patch.object(flux.stopping, "wait", return_value=False) as wait,
            patch("src.flux_bridge.time.monotonic") as clock,
            self.assertLogs("src.flux_bridge", "INFO") as logs,
        ):
            for now, expected, checks in (
                (0, True, 1),
                (4, False, 3),
                (4.9, False, 3),
                (5, False, 4),
                (8.9, False, 4),
                (9, True, 5),
            ):
                clock.return_value = now
                self.assertEqual(flux.available, expected)
                self.assertEqual(primary.call_count, checks)
        wait.assert_called_once()
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            ["FLUX available", "FLUX unavailable", "FLUX available"],
        )

    def test_slow_failure_skips_extra_sweep_and_queued_job_rechecks_once(self):
        primary = Mock(
            side_effect=[
                health(),
                httpx.ReadTimeout("slow"),
                health(),
                httpx.Response(200),
            ]
        )
        reserve = Mock()
        flux = self.workers(primary, reserve)
        with (
            patch.object(flux.stopping, "wait", return_value=False) as wait,
            patch("src.flux_bridge.time.monotonic", return_value=0) as clock,
            self.assertLogs("src.flux_bridge", "WARNING"),
        ):
            self.assertTrue(flux.available)
            clock.return_value = 4

            def unavailable(request):
                clock.return_value = 6
                return health(available=False)

            reserve.side_effect = unavailable
            self.assertFalse(flux.available)
            wait.assert_not_called()
            flux._render("test", [])
        wait.assert_called_once_with(1)
        self.assertEqual(methods(primary), ["GET", "GET", "GET", "POST"])
        reserve.assert_called_once()
        self.assertFalse(flux.waiting)

    def test_recovery_never_sends_references_to_an_incompatible_worker(self):
        primary = Mock(return_value=health(max_images=1))
        reserve = Mock(side_effect=[httpx.ConnectError("lost"), health()])
        flux = self.workers(primary, reserve)
        self.assertTrue(flux.available)
        with (
            patch.object(flux.stopping, "wait", return_value=False) as wait,
            self.assertRaises(httpx.ConnectError),
        ):
            flux._render("test", [b"face", b"pose"])
        wait.assert_called_once_with(1)
        self.assertFalse(flux.waiting)
        self.assertEqual(methods(primary) + methods(reserve), ["GET"] * 5)

    def test_fallback_retries_only_before_inference(self):
        for error, retry in (
            (httpx.ConnectError("disconnected"), True),
            (httpx.ConnectTimeout("unreachable"), True),
            (httpx.Response(429), True),
            (httpx.ReadTimeout("response lost"), False),
            (httpx.WriteTimeout("partially sent"), False),
            (httpx.RemoteProtocolError("disconnected"), False),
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

    def test_busy_primary_skipped_when_reserve_is_idle(self):
        def worker(busy):
            return httpx.Response(
                200, json={"size": 768, "available": True, "busy": busy}
            )

        primary = Mock(return_value=worker(True))
        reserve = Mock(side_effect=[worker(False), httpx.Response(200, content=png())])
        flux = self.workers(primary, reserve)
        self.assertTrue(flux.available)
        flux("Кот", "", "comic")
        self.assertEqual(primary.call_count, 1)
        self.assertEqual(reserve.call_count, 2)

    def test_both_busy_wait_then_recover_and_preserve_job(self):
        idle = {"size": 768, "available": True, "busy": False}
        busy = {**idle, "busy": True}
        primary = Mock(
            side_effect=[
                httpx.Response(200, json=idle),
                httpx.Response(429),
                httpx.Response(200, json=busy),
                httpx.Response(200, json=idle),
                httpx.Response(200, content=png()),
            ]
        )
        reserve = Mock(
            side_effect=[
                httpx.Response(200, json=idle),
                httpx.Response(429),
                httpx.Response(200, json=busy),
            ]
        )
        flux = self.workers(primary, reserve)
        with patch.object(flux.stopping, "wait", return_value=False) as wait:
            flux("Кот", "", "comic")
        self.assertEqual(wait.call_count, 2)
        self.assertEqual(
            primary.call_args_list[1].args[0].content, primary.call_args.args[0].content
        )
        self.assertFalse(flux.waiting)
        flux.screen.assert_called_once()

    def test_exhausted_busy_budget_never_spins(self):
        primary = Mock(
            side_effect=[
                httpx.Response(200, json={"size": 768, "available": True}),
                httpx.Response(429),
            ]
        )
        reserve = Mock()
        flux = self.workers(primary, reserve)
        flux.wait_seconds = 0
        with self.assertRaises(CapacityTimeout):
            flux("Кот", "", "comic")
        reserve.assert_not_called()
        self.assertFalse(flux.waiting)

    def test_repeated_rejections_do_not_starve_recovered_reserve(self):
        for error in (httpx.Response(429), httpx.ConnectError("rejected")):
            with self.subTest(error=error):
                primary = Mock(
                    side_effect=[health(), error, health(), httpx.Response(429)]
                )
                reserve = Mock(
                    side_effect=[
                        health(busy=True),
                        health(busy=True),
                        health(),
                        httpx.Response(200),
                    ]
                )
                flux = self.workers(primary, reserve)
                with patch.object(flux.stopping, "wait", return_value=False) as wait:
                    flux._render("test", [])
                self.assertEqual(wait.call_count, 2)
                self.assertEqual(methods(primary), ["GET", "POST", "GET", "POST"])
                self.assertEqual(methods(reserve), ["GET", "GET", "GET", "POST"])
                self.assertEqual(
                    primary.call_args.args[0].content, reserve.call_args.args[0].content
                )

    def test_no_retry_after_ambiguous_result_from_second_worker(self):
        for error in (httpx.ReadTimeout("lost"), httpx.Response(503)):
            with self.subTest(error=error):
                primary = Mock(side_effect=[health(), httpx.Response(429)])
                reserve = Mock(side_effect=[health(), error])
                flux = self.workers(primary, reserve)
                with (
                    patch.object(flux.stopping, "wait") as wait,
                    self.assertRaises(httpx.HTTPError),
                ):
                    flux._render("test", [])
                wait.assert_not_called()
                self.assertEqual(methods(primary), ["GET", "POST"])
                self.assertEqual(methods(reserve), ["GET", "POST"])
                self.assertFalse(flux.waiting)

    def test_failover_health_check_cannot_authorize_post_after_deadline(self):
        with patch("src.flux_bridge.time.monotonic", return_value=0) as clock:

            def delayed(request):
                self.assertEqual(request.method, "GET")
                clock.return_value = 1
                return health()

            primary = Mock(side_effect=[health(), httpx.Response(429)])
            reserve = Mock(side_effect=delayed)
            flux = self.workers(primary, reserve)
            flux.wait_seconds = 1
            with self.assertRaises(CapacityTimeout):
                flux._render("test", [])
        reserve.assert_called_once()
        self.assertFalse(flux.waiting)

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
        with (
            patch.object(refs, "face_portrait", return_value=b"portrait") as portrait,
            patch("src.local_llm.complete", return_value={"camera": "", "pose": ""}),
        ):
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
        self.assertIn("image 2 for the requested scene details", body["prompt"])
        self.assertNotIn("family", body["prompt"])
        self.assertEqual(flux.screen.call_count, 2)

    def test_sokolov_pose_uses_the_face_and_keeps_caption_private(self):
        primary = Mock(
            side_effect=[
                httpx.Response(
                    200, json={"size": 768, "available": True, "max_images": 1}
                ),
                httpx.Response(200, content=png()),
            ]
        )
        flux = self.workers(primary, Mock())
        pose = "Поднял обе руки над головой"
        with (
            patch.object(refs, "face_portrait", return_value=b"face"),
            patch("src.flux_bridge._label"),
            patch("src.local_llm.complete", return_value=None) as translate,
        ):
            flux("В аудитории", "Вопрос к Соколову", "photo", pose=pose)
        self.assertEqual(translate.call_args.args[1], pose)
        body = json.loads(primary.call_args.args[0].content)
        self.assertEqual([base64.b64decode(v) for v in body["images"]], [b"face"])
        scene = body["prompt"]
        self.assertIn("identity only", scene)
        self.assertLess(scene.index(pose), scene.index("В аудитории"))
        self.assertNotIn("Вопрос к Соколову", scene)
        self.assertNotIn("image 2", scene)
        with self.assertRaisesRegex(ValueError, MODERATION_ERROR):
            flux("Соколов", "", "photo", pose="nude")
        self.assertEqual(primary.call_count, 2)

    def test_invalid_pose_fails_before_loading_images_or_contacting_worker(self):
        primary, fallback = Mock(), Mock()
        flux = self.workers(primary, fallback)
        with patch.object(refs, "face_portrait") as portrait:
            for scene, pose, photo in (
                ("Соколов", "", None),
                ("Соколов", "Сидит", b"photo"),
                ("Кот", "", b"photo"),
            ):
                with (
                    self.subTest(scene=scene, pose=pose),
                    self.assertRaises(ValueError),
                ):
                    flux(
                        scene,
                        "",
                        "photo",
                        pose=pose,
                        reference=photo,
                        pose_from_reference=True,
                    )
            portrait.assert_not_called()
        primary.assert_not_called()
        fallback.assert_not_called()

    def test_full_body_in_scene_or_pose_uses_same_framing_at_low_quality(self):
        flux = self.workers(Mock(), Mock())
        text = "соколов стоит прямо в полный рост и смотрит в камеру"
        with (
            patch.object(refs, "face_portrait", return_value=b"face") as portrait,
            patch("src.local_llm.complete") as translate,
            patch.object(flux, "_render") as render,
            patch("src.flux_bridge.compose") as compose,
        ):
            translate.return_value = {
                "camera": "Full length",
                "pose": "He stands upright making direct eye contact.",
            }
            for prompt, pose in ((text, ""), ("Соколов в розовой рубашке", text)):
                flux(prompt, "Подпись", "photo", pose=pose)
                photo = render.call_args
                scene = photo.args[0]
                self.assertTrue(scene.startswith("Wide full-body"))
                self.assertIn("stands upright", scene)
                self.assertIn("direct eye contact", scene)
                self.assertIn("all limbs within the frame", scene)
                self.assertNotIn("both shoes", scene)
                self.assertIn(prompt, scene)
                self.assertNotIn("Подпись", scene)
                self.assertNotIn("exaggerated expression", scene)
                portrait.assert_called_with(full_body=True)
                self.assertTrue(compose.call_args.kwargs["full_body"])
                self.assertFalse(compose.call_args.kwargs["lowres"])
                flux(prompt, "Подпись", "lowres", pose=pose, lowres_strength=20)
                self.assertEqual(render.call_args, photo)
                self.assertTrue(compose.call_args.kwargs["full_body"])
                self.assertTrue(compose.call_args.kwargs["lowres"])
                self.assertEqual(compose.call_args.kwargs["strength"], 20)
            self.assertEqual(
                [call.args[1] for call in translate.call_args_list], [text] * 4
            )
        self.assertIn("exaggerated expression", build_scene("Кот", "lowres"))

    def test_custom_pose_translation_is_checked_before_rendering(self):
        flux = self.workers(Mock(), Mock())
        pose = "На одном колене"
        with (
            patch("src.local_llm.complete") as translate,
            patch.object(refs, "face_portrait", return_value=b"face"),
            patch.object(flux, "_render") as render,
            patch("src.flux_bridge.compose"),
        ):
            translate.return_value = {
                "camera": "Side view",
                "pose": "He kneels on one knee.",
            }
            flux("Соколов в парке", "Надпись", "photo", pose=pose)
            self.assertEqual(translate.call_args.args[1], pose)
            scene = render.call_args.args[0]
            self.assertLess(scene.index("Side view"), scene.index("kneels"))
            self.assertLess(scene.index("kneels"), scene.index("в парке"))
            translate.return_value = {"camera": "", "pose": "He is nude."}
            with self.assertRaisesRegex(ValueError, MODERATION_ERROR):
                flux("Соколов в парке", "", "photo", pose=pose)
            render.assert_called_once()

    def test_uploaded_pose_is_separate_from_identity(self):
        scene = build_scene(
            "Соколов на сцене",
            "comic",
            sokolov=True,
            uploaded=True,
            pose_from_reference=True,
        )
        self.assertIn("Edit image 1", scene)
        self.assertIn("entire head from image 2", scene)
        self.assertNotIn("head to toe", scene)
        self.assertNotIn("scene details", scene)
        self.assertNotIn("Sokolov", build_scene("Кот", "photo", uploaded=True))

    def test_photo_pose_is_first_and_full_length_only_for_standing_guide(self):
        primary = Mock(
            side_effect=[
                httpx.Response(
                    200, json={"size": 768, "available": True, "max_images": 2}
                ),
                httpx.Response(200, content=png()),
            ]
            * 2
        )
        flux = self.workers(primary, Mock())
        photo = refs.decode_upload(base64.b64encode(png(128)).decode())
        for guide in (None, b"standing"):
            with (
                patch.object(refs, "face_portrait", return_value=b"face"),
                patch.object(refs, "standing_guide", return_value=guide),
            ):
                flux(
                    "СОКОЛОВ в розовой рубашке",
                    "",
                    "photo",
                    reference=photo,
                    pose_from_reference=True,
                )
            body = json.loads(primary.call_args.args[0].content)
            self.assertEqual(
                [base64.b64decode(v) for v in body["images"]], [guide or photo, b"face"]
            )
            self.assertEqual("head to toe" in body["prompt"], bool(guide))
            self.assertIn("розовой рубашке", body["prompt"])
        self.assertEqual(flux.screen.call_count, 4)

    @unittest.skipUnless(font_path(), "No Cyrillic font installed")
    def test_full_length_caption_keeps_shoes_and_original_background(self):
        source = Image.new("RGB", (768, 768), "white")
        source.paste("black", (300, 730, 460, 760))
        raw = io.BytesIO()
        source.save(raw, "PNG")
        for caption in ("Подпись на всю ширину кадра", "Первая строка\nВторая строка"):
            result = compose(
                raw.getvalue(), caption, Mock(), font_path(), full_body=True
            )
            with (
                Image.open(io.BytesIO(result.png)) as meme,
                Image.open(io.BytesIO(result.background)) as background,
            ):
                self.assertIsNone(ImageChops.difference(background, source).getbbox())
                self.assertEqual(meme.size, source.size)
                self.assertEqual(meme.getpixel((384, 620)), (0, 0, 0))
                self.assertEqual(
                    meme.crop((0, 640, 768, 650)).getextrema()[0], (255, 255)
                )
                self.assertLess(meme.crop((0, 652, 768, 768)).getextrema()[0][0], 50)

    def test_longest_pose_and_scene_fit_the_worker(self):
        from experiments.flux_worker import Render
        from src.flux_bridge import STYLES

        for style in [*STYLES, "custom"]:
            scene = build_scene(
                "я" * 400,
                style,
                "к" * 100,
                sokolov=True,
                uploaded=True,
                pose="p" * 322,
                full_body=True,
            )
            self.assertEqual(Render(prompt=scene).prompt, scene)
            full = build_scene(
                "я" * 400,
                style,
                "к" * 100,
                sokolov=True,
                uploaded=True,
                pose_from_reference=True,
                full_body=True,
            )
            self.assertEqual(Render(prompt=full).prompt, full)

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
