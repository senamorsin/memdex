"""Exercise the real account/session DB and queue without a GPU or a catalogue."""

import base64
import json
import secrets
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import accounts, achievements, generation
from src.flux_bridge import Rendered

API = "/api/generation"
PROMPT = "Лисёнок летит на воздушном шаре"
CAPTION = "Понедельник\nПолёт нормальный"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
BACKGROUND = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        app = FastAPI()
        app.include_router(generation.router)
        self.state = app.state
        self.state.search = SimpleNamespace(catalogue=SimpleNamespace(items={"x": {}}))
        self.accounts = self.state.accounts = accounts.Accounts(root / "accounts.db")
        self.achievements = achievements.Achievements(self.accounts)
        self.headers = {None: {"X-Memdex": "1"}}
        with self.accounts.connection() as db:
            for uid in range(1, 5):
                db.execute(
                    "INSERT INTO users VALUES (?, ?, ?, ?, ?)",
                    (uid, str(uid), str(uid), b"", b""),
                )
                token = secrets.token_urlsafe(32)
                db.execute(
                    "INSERT INTO sessions VALUES (?, ?, ?)",
                    (accounts._digest(token), uid, int(time.time()) + 600),
                )
                self.headers[uid] = {
                    "Cookie": f"{accounts.COOKIE}={token}",
                    "X-Memdex": "1",
                    "X-Memdex-User": str(uid),
                }
        self.renderer = Mock(return_value=PNG, available=True)
        self.start(self.renderer, capacity=3)
        self.client = self.enterContext(TestClient(app))

    def start(self, renderer, **options):
        if hasattr(self.state, "generation"):
            self.state.generation.close()
        queue = generation.Generation(
            self.accounts, self.achievements, renderer, **options
        )
        self.state.generation = queue
        self.addCleanup(queue.close)

    def earn(self, count, uid=1):
        with self.accounts.connection() as db:
            db.executemany(
                """INSERT OR REPLACE INTO achievements(user_id, key, progress, activated_at)
                   VALUES (?, ?, ?, 0)""",
                [
                    (uid, key, item.goal)
                    for key, item in list(achievements.CHALLENGES.items())[:count]
                ],
            )

    def submit(self, uid=1, headers=None, **changes):
        return self.client.post(
            API,
            headers={**self.headers[uid], **(headers or {})},
            json={"prompt": PROMPT, "style": "comic", **changes},
        )

    def status(self, uid=1):
        response = self.client.get(API, headers=self.headers[uid])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "private, no-store")
        return response.json()

    def wait(self, state, uid=1):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = self.status(uid)
            if status["job"] and status["job"]["state"] == state:
                return status
            time.sleep(0.01)
        self.fail(f"Expected {state}, got {self.status(uid)}")

    def hold_worker(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def render(*_):
            if not release.wait(10):
                raise TimeoutError
            return PNG

        self.renderer.side_effect = render
        return release

    def test_guest_authentication_validation_and_moderation_before_reservation(self):
        self.earn(3)
        guest = self.status(None)
        self.assertEqual(guest["earned"], 0)
        self.assertIsNone(guest["job"])
        self.assertEqual(guest["results"], [])
        self.assertEqual(self.submit(None).status_code, 401)
        for headers, code in (
            ({"X-Memdex": ""}, 403),
            ({"Origin": "https://other.invalid"}, 403),
            ({"X-Memdex-User": "2"}, 409),
            ({"Idempotency-Key": "broken"}, 422),
        ):
            self.assertEqual(self.submit(headers=headers).status_code, code)
        for bad in (
            {"prompt": "  A "},
            {"prompt": "x" * 401},
            {"prompt": None},
            {"style": "unknown"},
            {"caption": "x" * 201},
            {"caption": "\x00"},
            {"caption": {}},
            {"source_id": ["x"]},
        ):
            response = self.submit(**bad)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn(PROMPT, response.text)
        self.assertEqual(self.submit(source_id="hidden").status_code, 404)
        self.assertEqual(self.submit(prompt="x" * 15000).status_code, 413)
        with patch.object(
            generation, "validate_prompt", side_effect=ValueError(PROMPT)
        ) as check:
            blocked = self.submit(caption=CAPTION)
            check.assert_called_once_with(PROMPT, CAPTION)
            self.assertEqual(blocked.status_code, 422)
            self.assertNotIn(PROMPT, blocked.text)
        self.assertEqual(self.status()["remaining"], 1)
        self.assertIsNone(self.status()["job"])
        self.renderer.assert_not_called()

    def test_credits_are_cumulative_and_server_controlled(self):
        spoof = self.submit(earned=11, remaining=10, unlimited=True, charged=False)
        self.assertEqual(spoof.status_code, 403)
        for earned, total, next_at in (
            (2, 0, 3),
            (3, 1, 5),
            (4, 1, 5),
            (5, 3, 7),
            (7, 5, 8),
            (8, 8, 10),
            (9, 8, 10),
            (10, 9, 11),
            (11, 10, None),
        ):
            self.earn(earned)
            status = self.status()
            self.assertEqual(
                (status["earned"], status["total"], status["next"]),
                (earned, total, next_at),
            )
            if earned == 3:
                self.assertEqual(self.submit().status_code, 202)
                self.wait("done")
                self.assertEqual(self.submit().status_code, 403)
            else:
                self.assertEqual(status["remaining"], max(0, total - 1))

    def test_unlimited_access_is_private_durable_and_independent_of_rewards(self):
        with self.accounts.connection() as db:
            db.execute("INSERT INTO generation_unlimited(user_id) VALUES (1)")
        self.start(self.renderer)
        for uid in (None, 2):
            self.assertFalse(self.status(uid)["unlimited"])
        self.assertEqual(self.submit(2, user_id=1, unlimited=True).status_code, 403)
        stale = {**self.headers[2], "X-Memdex-User": "1"}
        self.assertEqual(self.client.get(API, headers=stale).status_code, 409)
        status = self.status()
        self.assertTrue(status["unlimited"])
        self.assertEqual(status["earned"], 0)
        for field in ("total", "remaining", "next"):
            self.assertIsNone(status[field])
        for count in range(1, max(generation.GRANTS.values()) + 2):
            self.assertEqual(self.submit().status_code, 202)
            self.assertEqual(len(self.wait("done")["results"]), count)
        self.earn(3)
        with self.accounts.connection() as db:
            db.execute("DELETE FROM generation_unlimited WHERE user_id=1")
        self.assertEqual(self.status()["remaining"], 1)
        self.assertEqual(self.submit(charged=False).status_code, 202)
        self.assertEqual(self.wait("done")["remaining"], 0)
        self.assertEqual(self.submit().status_code, 403)

    def test_unlimited_preserves_queue_limits_and_replay_protection(self):
        self.start(self.renderer, capacity=1)
        release = self.hold_worker()
        with self.accounts.connection() as db:
            db.execute("INSERT INTO generation_unlimited(user_id) VALUES (1), (2)")
        headers = {"Idempotency-Key": str(uuid4())}
        job = self.submit(headers=headers).json()["job"]
        self.wait("running")
        replay = self.submit(headers=headers).json()
        self.assertEqual(replay["job"]["id"], job["id"])
        self.assertEqual(self.submit().status_code, 409)
        self.assertEqual(self.submit(2).status_code, 429)
        release.set()
        self.assertTrue(self.wait("done")["unlimited"])
        self.renderer.assert_called_once()

    def test_lowres_routes_caption_and_charges_one_generation(self):
        self.earn(3)
        self.renderer.return_value = Rendered(PNG, BACKGROUND)
        response = self.submit(style="lowres", caption=CAPTION)
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.wait("done")["remaining"], 0)
        self.renderer.assert_called_once_with(PROMPT, CAPTION, "lowres")

    def test_editable_idea_requires_credit_but_does_not_spend_it(self):
        def idea(topic, uid=1):
            return self.client.post(
                API + "/idea", headers=self.headers[uid], json={"topic": topic}
            )

        with patch.object(
            generation.meme_ideas,
            "draft",
            return_value={"prompt": PROMPT, "caption": CAPTION},
        ) as model:
            self.assertEqual(idea("Кот", None).status_code, 401)
            self.assertEqual(idea("Кот").status_code, 403)
            self.earn(3)
            for topic in (None, {}, "", "  ", "д" * 81, "ввод\x00", "nude"):
                self.assertEqual(idea(topic).status_code, 422)
            model.assert_not_called()
            draft = idea(" ИИ ")
            model.assert_called_once_with("ИИ", previous=None)
            self.assertEqual(draft.json(), {"prompt": PROMPT, "caption": CAPTION})
            self.assertEqual(draft.headers["cache-control"], "private, no-store")
            variant = self.client.post(
                API + "/idea",
                headers=self.headers[1],
                json={"topic": "ИИ", "previous": draft.json()},
            )
            self.assertEqual(variant.status_code, 200)
            model.assert_called_with("ИИ", previous=draft.json())
            self.assertEqual(self.status()["remaining"], 1)
            self.assertIsNone(self.status()["job"])
            model.side_effect = RuntimeError(PROMPT)
            failed = idea("Дедлайн")
            self.assertEqual(failed.status_code, 503)
            self.assertNotIn(PROMPT, failed.text)
            self.assertFalse(self.state.generation.drafting)
            self.renderer.assert_not_called()

    def test_idea_concurrency_is_bounded_per_user_and_globally(self):
        for uid in (1, 2, 3):
            self.earn(3, uid)
        queue = self.state.generation
        arrived = threading.Barrier(3)
        release = threading.Event()

        def hold(topic, *, previous=None):
            arrived.wait(5)
            release.wait(5)
            return {"prompt": PROMPT, "caption": CAPTION}

        with (
            patch.object(generation.meme_ideas, "draft", side_effect=hold),
            ThreadPoolExecutor(2) as pool,
        ):
            jobs = [pool.submit(queue.idea, uid, "Сессия") for uid in (1, 2)]
            arrived.wait(5)
            try:
                for uid in (1, 3):
                    response = self.client.post(
                        API + "/idea", headers=self.headers[uid], json={"topic": "Кот"}
                    )
                    self.assertEqual(response.status_code, 429)
            finally:
                release.set()
            for job in jobs:
                self.assertEqual(job.result()["caption"], CAPTION)

    def test_idea_does_not_wait_for_gpu_or_load_history_and_checks_pending_credit(self):
        self.earn(3)
        queue = self.state.generation
        draft = {"prompt": PROMPT, "caption": CAPTION}
        with (
            patch.object(
                type(queue),
                "available",
                new_callable=PropertyMock,
                side_effect=AssertionError,
            ),
            patch.object(queue, "_status", side_effect=AssertionError),
            patch.object(generation.meme_ideas, "draft", return_value=draft),
        ):
            self.assertEqual(queue.idea(1, "Полёт"), draft)
        self.hold_worker()
        self.assertEqual(self.submit().status_code, 202)
        self.wait("running")
        response = self.client.post(
            API + "/idea", headers=self.headers[1], json={"topic": "Полёт"}
        )
        self.assertEqual(response.status_code, 403)

    def test_translation_overlaps_review_without_submitting_or_crossing_accounts(self):
        self.earn(5)
        self.earn(3, 2)
        queue = self.state.generation
        self.renderer.translate = True
        draft = {"prompt": PROMPT, "caption": CAPTION}
        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def translate(prompt):
            started.set()
            release.wait(5)
            return "A fox cub in a balloon"

        with (
            patch.object(generation.meme_ideas, "draft", return_value=draft),
            patch(
                "src.generation_translation.translate", side_effect=translate
            ) as gemma,
        ):
            try:
                self.assertEqual(queue.idea(1, "Полёт"), draft)
                self.assertTrue(started.wait(1))
                self.assertIsNone(self.status()["job"])
                self.assertEqual(self.status()["remaining"], 3)
                self.renderer.assert_not_called()
                self.assertEqual(self.submit(2, prepared="external").status_code, 202)
                self.wait("done", 2)
                self.assertNotIn("prepared", self.renderer.call_args.kwargs)
                self.assertEqual(
                    self.submit(caption="Новый текст", style="photo").status_code, 202
                )
                self.wait("done")
                job = self.renderer.call_args.kwargs["prepared"]
                self.assertFalse(job.ready.is_set())
            finally:
                release.set()
            self.assertEqual(job.result(), "A fox cub in a balloon")
            gemma.assert_called_once_with(PROMPT)
            self.assertEqual(self.submit().status_code, 202)
            self.wait("done")
            self.assertNotIn("prepared", self.renderer.call_args.kwargs)

    def test_edited_scene_drops_preparation_and_sokolov_never_speculates(self):
        self.earn(5)
        self.renderer.translate = True
        draft = {"prompt": PROMPT, "caption": CAPTION}
        with (
            patch.object(generation.meme_ideas, "draft", return_value=draft),
            patch(
                "src.generation_translation.translate", return_value="A fox cub"
            ) as gemma,
        ):
            queue = self.state.generation
            queue.idea(1, "Соколов")
            self.assertFalse(queue.translations.drafts)
            queue.idea(1, "Полёт")
            self.assertTrue(queue.translations.drafts[1].ready.wait(1))
            self.assertEqual(self.submit(prompt=PROMPT + " над рекой").status_code, 202)
            self.wait("done")
            self.assertNotIn("prepared", self.renderer.call_args.kwargs)
            self.assertFalse(queue.translations.drafts)
            gemma.assert_called_once_with(PROMPT)

    def test_waiting_job_can_translate_during_another_render_without_reordering(self):
        self.earn(3)
        self.earn(3, 2)
        self.renderer.translate = True
        queue = self.state.generation
        release = self.hold_worker()
        translated = threading.Event()
        second = "Зелёный чайник играет в хоккей"

        def finish(text):
            translated.set()
            return "A green kettle plays hockey"

        with patch("src.generation_translation.translate", side_effect=finish) as gemma:
            self.assertEqual(self.submit().status_code, 202)
            self.wait("running")
            gemma.assert_not_called()
            self.assertEqual(self.submit(2, prompt=second).status_code, 202)
            self.assertTrue(translated.wait(2))
            self.assertEqual(queue.status(2)["job"]["state"], "queued")
            self.renderer.assert_called_once_with(PROMPT, "", "comic")
            self.renderer.side_effect = None
            release.set()
            self.wait("done", 2)
            self.assertEqual(
                self.renderer.call_args.kwargs["prepared"].result(),
                "A green kettle plays hockey",
            )
            self.assertEqual(self.renderer.call_count, 2)
            gemma.assert_called_once_with(second)

    def test_previous_idea_fits_when_json_escapes_russian_text(self):
        self.earn(3)
        previous = {
            "prompt": ("Дружелюбный котёнок танцует " * 12).strip(),
            "caption": "Праздничное настроение включается после горячего кофе с молоком.",
        }
        with patch.object(
            generation.meme_ideas,
            "draft",
            return_value={"prompt": PROMPT, "caption": CAPTION},
        ) as model:
            response = self.client.post(
                API + "/idea",
                headers=self.headers[1],
                content=json.dumps({"topic": "Кофе", "previous": previous}),
            )
        self.assertEqual(response.status_code, 200)
        model.assert_called_once_with("Кофе", previous=previous)

    def test_random_is_resolved_once_and_remembered_on_retries(self):
        self.earn(3)
        key = {"Idempotency-Key": str(uuid4())}
        with patch.object(
            generation.secrets, "choice", return_value="engraving"
        ) as choice:
            job = self.submit(style="random", headers=key).json()["job"]
            done = self.wait("done")
            repeated = self.submit(style="random", headers=key).json()["job"]
            choice.assert_called_once()
            self.assertGreater(len(choice.call_args.args[0]), 3)
        self.assertEqual(repeated["id"], job["id"])
        self.assertEqual(job["style"], "engraving")
        self.assertEqual(done["results"][0]["style"], job["style"])
        self.renderer.assert_called_once_with(PROMPT, "", "engraving")

    def test_custom_style_upload_and_strength_are_ephemeral(self):
        self.earn(5)
        reference = base64.b64encode(PNG).decode()
        for changes in (
            {"style": "custom", "custom_style": "x" * 101},
            {"style": "custom", "custom_style": "nude"},
            {"style": "photo", "custom_style": "другое"},
            {"style": "lowres", "lowres_strength": 0},
            {"style": "lowres", "lowres_strength": True},
            {"style": "lowres", "lowres_strength": 101},
            {"style": "lowres", "lowres_strength": 1.1},
            {"style": "photo", "lowres_strength": 50},
            {"reference": "http://example.org/ref.png"},
            {"reference": "AAAA"},
            {"reference": ["abc"]},
            {"topic": "nude"},
        ):
            self.assertEqual(self.submit(**changes).status_code, 422)
        self.renderer.assert_not_called()
        accepted = self.submit(
            style="custom",
            custom_style="Гуашь",
            topic="Вечер",
            reference=reference,
            caption=CAPTION,
        )
        self.assertEqual(accepted.status_code, 202)
        first = self.wait("done")
        self.assertEqual(first["remaining"], 2)
        opts = self.renderer.call_args.kwargs
        self.assertEqual(opts["custom_style"], "Гуашь")
        self.assertEqual(opts["topic"], "Вечер")
        self.assertTrue(opts["reference"].startswith(b"\xff\xd8"))
        for private in (reference, "Гуашь", PROMPT, CAPTION, "Вечер"):
            self.assertNotIn(private, str(first))
        self.assertEqual(
            self.submit(style="lowres", lowres_strength=88).status_code, 202
        )
        self.assertEqual(self.wait("done")["remaining"], 1)
        self.renderer.assert_called_with(PROMPT, "", "lowres", lowres_strength=88)
        self.assertEqual(self.submit(style="custom").status_code, 202)
        self.assertEqual(self.wait("done")["remaining"], 0)
        self.renderer.assert_called_with(PROMPT, "", "custom")

    def test_sokolov_pose_checked_before_reservation_and_only_sent_to_renderer(self):
        self.earn(5)
        scene = "Соколов в аудитории"
        upload = base64.b64encode(PNG).decode()
        for bad in (
            {"pose": None},
            {"pose": "п" * 161},
            {"pose": "руки\nвверх"},
            {"pose": "nude"},
            {"pose": "сидит", "prompt": "Кот"},
            {"pose_from_reference": 1, "reference": upload},
            {"pose_from_reference": True},
            {"pose_from_reference": True, "reference": upload, "pose": "сидит"},
            {"pose_from_reference": True, "reference": upload, "prompt": "Кот"},
        ):
            with self.subTest(bad=bad):
                response = self.submit(**{"prompt": scene, **bad})
                self.assertEqual(response.status_code, 422)
        self.renderer.assert_not_called()
        self.assertEqual(self.status()["remaining"], 3)
        self.assertIsNone(self.status()["job"])
        pose = "Скрестил руки на груди"
        self.assertEqual(self.submit(prompt=scene, pose=" " + pose).status_code, 202)
        done = self.wait("done")
        self.assertNotIn(pose, str(done))
        self.renderer.assert_called_once_with(scene, "", "comic", pose=pose)
        self.assertEqual(
            self.submit(
                topic="О Соколове", pose_from_reference=True, reference=upload
            ).status_code,
            202,
        )
        self.assertEqual(self.wait("done")["remaining"], 1)
        opts = self.renderer.call_args.kwargs
        self.assertTrue(opts["pose_from_reference"])
        self.assertTrue(opts["reference"].startswith(b"\xff\xd8"))
        self.assertNotIn("pose", opts)

    def test_fifo_capacity_and_account_reservations(self):
        release = self.hold_worker()
        for uid in range(1, 5):
            self.earn(5, uid)
        first = self.submit(1, style="photo")
        self.assertEqual(first.status_code, 202)
        self.assertEqual(first.headers["cache-control"], "private, no-store")
        self.assertEqual(self.wait("running")["remaining"], 2)
        self.assertEqual(self.submit(1).status_code, 409)
        self.assertEqual(self.submit(2, style="pixel").json()["job"]["ahead"], 1)
        self.assertEqual(self.submit(3, style="clay").json()["job"]["ahead"], 2)
        self.assertEqual(self.status(2)["job"]["state"], "queued")
        self.assertEqual(self.submit(4).status_code, 429)
        self.assertEqual(self.status(4)["remaining"], 3)
        release.set()
        self.wait("done", 3)
        self.assertEqual(
            [call.args[2] for call in self.renderer.call_args_list],
            ["photo", "pixel", "clay"],
        )

    def test_concurrent_posts_and_replays_charge_once_per_account(self):
        self.earn(5)
        self.earn(5, 2)
        release = self.hold_worker()
        key = str(uuid4())
        headers = {"Idempotency-Key": key}
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: self.submit(headers=headers), range(8)))
            self.assertEqual({r.status_code for r in responses}, {202})
            self.assertEqual(len({r.json()["job"]["id"] for r in responses}), 1)
            unique = list(pool.map(lambda _: self.submit(2), range(8)))
            self.assertEqual(sum(r.status_code == 202 for r in unique), 1)
            self.assertEqual(sum(r.status_code == 409 for r in unique), 7)
        release.set()
        self.wait("done", 2)
        self.start(self.renderer)
        replay = self.submit(headers={"Idempotency-Key": key.upper().replace("-", "")})
        self.assertEqual(replay.json()["remaining"], 2)
        self.assertEqual(self.renderer.call_count, 2)
        self.assertEqual(self.submit(2, headers=headers).status_code, 202)
        self.assertEqual(self.wait("done", 2)["remaining"], 1)
        self.assertEqual(self.renderer.call_count, 3)

    def test_second_server_can_read_but_cannot_interrupt_the_queue(self):
        self.earn(3)
        release = self.hold_worker()
        self.assertEqual(self.submit().status_code, 202)
        running = self.wait("running")["job"]
        second = accounts.Accounts(self.accounts.path)
        with closing(
            generation.Generation(second, self.achievements, self.renderer)
        ) as other:
            status = other.status(1)
            self.assertFalse(status["available"])
            self.assertEqual(status["job"], running)
        self.assertEqual(self.status()["job"], running)
        release.set()
        self.wait("done")
        self.start(None)
        with closing(
            generation.Generation(second, self.achievements, self.renderer)
        ) as other:
            self.assertTrue(other.status(1)["available"])
            self.assertEqual(other.status(1)["remaining"], 0)

    def test_replay_of_replaced_failed_job_does_not_spend_a_credit(self):
        self.earn(5)
        key = {"Idempotency-Key": str(uuid4())}
        self.renderer.side_effect = [RuntimeError(), PNG]
        failed = self.submit(headers=key, source_id="x").json()["job"]
        self.assertEqual(self.wait("failed")["remaining"], 3)
        self.assertEqual(self.submit().status_code, 202)
        done = self.wait("done")
        self.start(self.renderer)
        replay = self.submit(headers=key, source_id="x")
        self.assertEqual(replay.status_code, 202)
        self.assertEqual(replay.json(), done)
        self.assertEqual(self.renderer.call_count, 2)
        with self.accounts.connection() as db:
            receipt = db.execute(
                "SELECT source_id FROM generations WHERE id=?", (failed["id"],)
            ).fetchone()
            self.assertIsNone(receipt["source_id"])

    def test_shutdown_refunds_running_and_queued_work_and_ignores_late_results(self):
        self.start(self.renderer, workers=2)
        release = self.hold_worker()
        for uid in (1, 2, 3):
            self.earn(3, uid)
            self.assertEqual(self.submit(uid).status_code, 202)
        self.wait("running", 1)
        self.wait("running", 2)
        self.assertEqual(self.status(3)["job"]["ahead"], 2)
        with ThreadPoolExecutor(max_workers=1) as pool:
            shutdown = pool.submit(self.state.generation.close)
            self.wait("failed", 1)
            release.set()
            shutdown.result()
        self.assertEqual(self.renderer.call_count, 2)
        self.start(self.renderer)
        for uid in (1, 2, 3):
            status = self.status(uid)
            self.assertEqual(status["job"]["state"], "failed")
            self.assertEqual(status["remaining"], 1)
            self.assertEqual(status["results"], [])

    def test_owner_only_results_survive_restart_and_expire_without_regrant(self):
        self.earn(5)
        self.renderer.return_value = Rendered(PNG, BACKGROUND)
        response = self.submit(source_id="x", caption=CAPTION)
        job = response.json()["job"]
        self.assertEqual(job["source_id"], "x")
        done = self.wait("done")
        self.assertEqual(done["remaining"], 2)
        self.renderer.assert_called_once_with(PROMPT, CAPTION, "comic")
        path = f"{API}/{job['id']}/result"
        background = path + "?background=true"
        result = done["results"][0]
        self.assertEqual(result["id"], job["id"])
        self.assertEqual(result["source_id"], "x")
        self.assertIsInstance(result["created_at"], int)
        for uid in (None, 2):
            for url in (path, background):
                r = self.client.get(url, headers=self.headers[uid])
                self.assertEqual(r.status_code, 404)
                self.assertEqual(r.headers["cache-control"], "private, no-store")
            self.assertEqual(self.status(uid)["results"], [])
        self.renderer.available = False
        self.assertFalse(self.status()["available"])
        self.assertEqual(self.submit().status_code, 503)
        self.start(None)
        self.assertEqual(self.status()["results"], [result])
        self.assertEqual(self.submit().status_code, 503)
        for url, data in ((path, PNG), (background, BACKGROUND)):
            image = self.client.get(url, headers=self.headers[1])
            self.assertEqual(image.headers["content-type"], "image/png")
            self.assertEqual(image.headers["cache-control"], "private, no-store")
            self.assertEqual(image.content, data)
        with self.accounts.connection() as db:
            db.execute("UPDATE generations SET finished_at=finished_at-86400")
        for url in (path, background):
            self.assertEqual(
                self.client.get(url, headers=self.headers[1]).status_code, 404
            )
        self.assertEqual(self.status()["results"], [])
        self.start(self.renderer)
        self.assertEqual(self.status()["remaining"], 2)
        with self.accounts.connection() as db:
            row = db.execute("SELECT png, background FROM generations").fetchone()
            self.assertEqual(tuple(row), (None, None))

    def test_existing_receipts_migrate_and_fall_back_to_final_image(self):
        self.earn(5)
        old = self.submit().json()["job"]
        self.wait("done")
        self.state.generation.close()
        with self.accounts.connection() as db:
            db.execute("ALTER TABLE generations DROP COLUMN background")
            db.execute("ALTER TABLE generations DROP COLUMN charged")
            db.execute("ALTER TABLE generations DROP COLUMN style")
            db.execute("DROP TABLE generation_unlimited")
        self.start(self.renderer)
        self.assertFalse(self.status()["unlimited"])
        self.assertEqual(self.status()["remaining"], 2)
        self.assertTrue(self.status()["available"])
        self.renderer.return_value = Rendered(PNG, None)
        new = self.submit().json()["job"]
        self.assertEqual(self.wait("done")["remaining"], 1)
        for job in (old, new):
            path = f"{API}/{job['id']}/result?background=true"
            self.assertEqual(
                self.client.get(path, headers=self.headers[1]).content, PNG
            )

    def test_invalid_background_refunds_the_entire_job(self):
        self.earn(3)
        for invalid in (b"not a PNG", PNG + bytes(4 << 20)):
            self.renderer.return_value = Rendered(PNG, invalid)
            self.assertEqual(self.submit().status_code, 202)
            failed = self.wait("failed")
            self.assertEqual(failed["remaining"], 1)
            self.assertEqual(failed["results"], [])

    def test_failures_refund_without_leaking_inputs_or_internal_errors(self):
        self.earn(3)
        self.renderer.side_effect = [
            RuntimeError(PROMPT),
            ValueError(CAPTION),
            b"invalid",
            ValueError(generation.MODERATION_ERROR),
            PNG,
        ]
        for attempt in range(4):
            self.assertEqual(self.submit(caption=CAPTION).status_code, 202)
            status = self.wait("failed")
            self.assertEqual(status["remaining"], 1)
            self.assertEqual(status["results"], [])
            message = generation.MODERATION_ERROR if attempt == 3 else generation.FAILED
            self.assertEqual(status["job"]["error"], message)
            with self.accounts.connection() as db:
                dump = "\n".join(db.iterdump())
                self.assertNotIn(PROMPT, dump)
                self.assertNotIn(CAPTION, dump)
        self.assertEqual(self.submit().status_code, 202)
        self.assertEqual(self.wait("done")["remaining"], 0)
        with self.accounts.connection() as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM generations").fetchone()[0], 1
            )

    def test_failed_storage_and_startup_interruption_release_reservations(self):
        self.earn(3)
        self.earn(3, 2)
        with self.accounts.connection() as db:
            db.execute("""CREATE TRIGGER reject_png BEFORE UPDATE OF png ON generations
                          WHEN NEW.png IS NOT NULL BEGIN SELECT RAISE(ABORT, 'test'); END""")
        self.assertEqual(self.submit().status_code, 202)
        self.assertEqual(self.wait("failed")["remaining"], 1)
        self.state.generation.close()
        with self.accounts.connection() as db:
            db.execute("UPDATE generations SET state='running', error=NULL")
            db.execute(
                "INSERT INTO generations(id, user_id, state) VALUES ('old', 2, 'queued')"
            )
        self.start(None)
        for uid in (1, 2):
            status = self.status(uid)
            self.assertEqual(status["remaining"], 1)
            self.assertEqual(status["job"]["state"], "failed")
            self.assertEqual(status["job"]["error"], generation.INTERRUPTED)
