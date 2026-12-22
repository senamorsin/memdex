import hashlib
import io
import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from src.editor import Edit, EditQueue, Vpysano, router

BODY = {"text": "Привет", "left": .1, "top": .2, "right": .9, "bottom": .5}


class EditorIntegrationTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, MEMDEX_ACCOUNTS_DB=str(root / "test.sqlite3")))

    def test_only_completed_edits_by_the_owner_count_towards_achievements(self):
        from src.api import app

        with (
            patch.dict(os.environ, MEMDEX_EDITOR="vpysano"),
            patch("src.api.Search", **{"return_value.meta": {"scope": "full"}}) as search,
            patch("src.api.SearchLog"),
            patch("src.api.Vpysano") as model,
            TestClient(app) as client,
        ):
            model.return_value.return_value = b"png"
            model.return_value.configured = True
            engine = search.return_value
            engine.catalogue.items = {"visible": None}
            engine.catalogue.aliases = {}
            engine.records = {"visible": {"image_path": "visible.png"}}
            engine.cleared = None
            engine.meta = {"scope": "full"}

            def register(browser, username):
                browser.headers["X-Memdex"] = "1"
                profile = browser.post("/api/account/register", json={
                    "username": username, "password": "Демо_1234",
                }).json()
                browser.headers["X-Memdex-User"] = str(profile["user"]["id"])
                for key in ("designer", "secret3"):
                    response = browser.post(f"/api/achievements/{key}/activate")
                    self.assertEqual(response.status_code, 200)

            def edit(text, parent=None):
                response = client.post("/api/meme/visible/edits", json={**BODY, "text": text, "parent": parent})
                self.assertEqual(response.status_code, 202)
                job = response.json()["job"]
                for _ in range(100):
                    if client.get(f"/api/edits/{job}").json()["state"] == "done":
                        return job
                    time.sleep(.01)
                self.fail("editor did not finish")

            def awards(response):
                return {c["key"] for c in response.json()["achievements"] if c["earned"]}

            other = TestClient(app)
            self.addCleanup(other.close)
            register(client, "Автор")
            register(other, "Зритель")
            first = edit("Вопросов нет!")
            self.assertEqual(awards(client.post(f"/api/edits/{first}/saved")), {"secret3"})
            second = edit("Ура", first)
            saved = f"/api/edits/{second}/saved"
            self.assertEqual(other.post(saved).status_code, 404)
            self.assertFalse(awards(other.get("/api/account")))
            self.assertEqual(awards(client.get("/api/account")), {"secret3"})
            self.assertEqual(awards(client.post(saved)), {"designer", "secret3"})

    def test_multi_gpu_editor_metadata(self):
        from src.api import app

        config = {
            "MEMDEX_EDITOR": "lama",
            "MEMDEX_LAMA_DEVICE": "cuda",
            "MEMDEX_LAMA_GPUS": "3",
            "MEMDEX_LAMA_WORKERS": "6",
        }
        with (
            patch.dict(os.environ, config),
            patch("src.api.Search", **{"return_value.meta": {"scope": "full"}}),
            patch("src.api.SearchLog"),
            patch("src.lama.Lama.configured", True),
            patch("src.lama.Lama._create_session") as create,
            TestClient(app) as client,
        ):
            self.assertEqual(create.call_count, 6)
            self.assertEqual(client.get("/api/editor").json(), {
                "name": "LaMa", "device": "cuda", "workers": 6, "gpus": 3, "sessions_per_gpu": 2,
            })

    def test_lama_workers_and_metadata(self):
        from src.api import app

        with (
            patch.dict(os.environ, {"MEMDEX_EDITOR": "lama", "MEMDEX_LAMA_DEVICE": "cpu",
                                    "MEMDEX_LAMA_WORKERS": "3", "MEMDEX_LAMA": "absent-test.onnx"}),
            patch("src.api.Search", **{"return_value.meta": {"scope": "full"}}) as search,
            patch("src.api.SearchLog"),
            TestClient(app) as client,
        ):
            search.return_value.catalogue.items = {"visible": None}
            self.assertEqual(client.get("/api/editor").json(),
                             {"name": "LaMa", "device": "cpu", "workers": 3})
            self.assertEqual(client.post("/api/meme/visible/edits", json=BODY).status_code, 503)
        self.assertFalse(any(thread.is_alive() for thread in app.state.edits.threads))

    def test_application_lifespan_and_routes(self):
        from src.api import app

        with patch("src.api.Search", **{"return_value.meta": {"scope": "full"}}) as search, patch("src.api.SearchLog"), patch("src.api.Vpysano") as model:
            search.return_value.catalogue.items = {"visible": None}
            model.return_value.configured = False
            with TestClient(app) as client:
                self.assertEqual(len(app.state.edits.threads), 1)
                self.assertIn('href="/editor"', client.get("/").text)
                self.assertIn('id="generate"', client.get("/editor?id=visible").text)
                self.assertEqual(client.get("/ui/editor.js").status_code, 200)
                self.assertEqual(client.post("/api/meme/visible/edits", json=BODY).status_code, 503)
            self.assertFalse(app.state.edits.thread.is_alive())


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = []

        def generate(path, edit):
            self.calls.append((path, edit.text))
            self.started.set()
            self.release.wait(3)
            if edit.text == "Ошибка":
                raise RuntimeError("model failed")
            return b"png"

        generate.configured = True
        generate.name = "LaMa"
        app = FastAPI()
        app.include_router(router)
        app.state.search = SimpleNamespace(
            catalogue=SimpleNamespace(items={"visible": None}),
            records={"visible": {"image_path": "local.png"}, "hidden": {}},
        )
        self.queue = app.state.edits = EditQueue(generate, capacity=2)
        self.addCleanup(self.queue.close)
        self.addCleanup(self.release.set)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def submit(self, text):
        response = self.client.post("/api/meme/visible/edits", json={**BODY, "text": text})
        self.assertEqual(response.status_code, 202)
        return "/api/edits/" + response.json()["job"]

    def wait_done(self, url):
        for _ in range(100):
            if self.client.get(url).json()["state"] == "done":
                return
            time.sleep(.01)
        self.fail("worker did not finish")

    def test_fifo_capacity_result_and_expiry(self):
        first = self.submit("Один")
        self.assertTrue(self.started.wait(1))
        second = self.submit("Два")
        self.assertEqual(self.client.get(first).json()["state"], "running")
        self.assertEqual(self.client.get(second).json(), {"state": "queued", "ahead": 1})
        self.assertEqual(self.client.get(second + "/result").status_code, 409)
        self.assertEqual(self.client.post("/api/meme/visible/edits", json=BODY).status_code, 429)
        self.release.set()
        self.wait_done(second)
        self.assertEqual(self.calls, [("local.png", "Один"), ("local.png", "Два")])
        result = self.client.get(first + "/result")
        self.assertEqual(result.content, b"png")
        self.assertEqual(result.headers["content-type"], "image/png")
        with self.queue.condition:
            self.queue.jobs[first.split("/")[-1]].expires = time.monotonic() - 1
        self.assertEqual(self.client.get(first + "/result").status_code, 404)

    def test_validation_and_moderation(self):
        self.assertEqual(self.client.get("/api/editor").json(), {"name": "LaMa"})
        post = self.client.post
        for changes in ({"text": " "}, {"text": "a\nb"}, {"text": "а"*65},
                        {"left": .99}, {"top": -.1}, {"bottom": 2}):
            self.assertEqual(post("/api/meme/visible/edits", json={**BODY, **changes}).status_code, 422)
        for key in ("hidden", "unknown"):
            self.assertEqual(post(f"/api/meme/{key}/edits", json=BODY).status_code, 404)
        self.queue.generate.configured = False
        self.assertEqual(post("/api/meme/visible/edits", json=BODY).status_code, 503)
        self.assertFalse(self.calls)

    def test_edit_from_previous_result_requires_matching_unexpired_source(self):
        first = self.submit("Один")
        key = first.rsplit("/", 1)[-1]
        body = {**BODY, "parent": key}
        url = "/api/meme/visible/edits"
        self.assertEqual(self.client.post(url, json=body).status_code, 409)
        self.release.set()
        self.wait_done(first)
        with self.assertRaises(HTTPException) as error:
            self.queue.submit("another.png", Edit(**body))
        self.assertEqual(error.exception.status_code, 409)
        response = self.client.post(url, json=body)
        self.assertEqual(response.status_code, 202)
        second = "/api/edits/" + response.json()["job"]
        self.wait_done(second)
        self.assertEqual(self.client.get(second).json()["parent"], key)
        self.assertEqual(self.calls[1][0].getvalue(), b"png")
        with self.queue.condition:
            self.queue.jobs[key].expires = time.monotonic() - 1
        self.assertEqual(self.client.post(url, json=body).status_code, 409)

    def screened_image(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "original.png"
        Image.new("RGB", (4, 3), "white").save(path)
        search = self.client.app.state.search
        search.records["visible"]["image_path"] = str(path)
        search.cleared = {"visible": hashlib.sha256(path.read_bytes()).hexdigest()}
        return path

    def test_screened_original_and_authorized_parent_use_verified_bytes(self):
        from src import previews

        path = self.screened_image()
        self.release.set()
        with patch("src.previews.read", wraps=previews.read) as read:
            first = self.submit("Один")
            self.wait_done(first)
            self.assertEqual(self.calls[0][0].getvalue(), path.read_bytes())
            body = {**BODY, "parent": first.rsplit("/", 1)[-1]}
            response = self.client.post("/api/meme/visible/edits", json=body)
            self.assertEqual(response.status_code, 202)
            self.wait_done("/api/edits/" + response.json()["job"])
            self.assertEqual(self.calls[1][0].getvalue(), b"png")
            read.assert_called_once_with(self.client.app.state.search, "visible")

    def test_screened_original_changed_while_queued(self):
        path = self.screened_image()
        first = self.submit("Один")
        self.assertTrue(self.started.wait(1))
        second = self.submit("Два")
        self.assertEqual(self.client.get(second).json()["state"], "queued")
        Image.new("RGB", (4, 3), "black").save(path)
        with self.assertLogs("src.editor", level="ERROR"):
            self.release.set()
            self.queue.close()
        self.assertEqual(self.client.get(first).json()["state"], "done")
        self.assertEqual(self.client.get(second).json()["state"], "failed")
        self.assertEqual(self.client.get(second + "/result").status_code, 409)
        self.assertEqual(len(self.calls), 1)

    def test_screened_symlink_rejected_even_with_matching_hash(self):
        path = self.screened_image()
        target = path.rename(path.with_name("target.png"))
        path.symlink_to(target)
        with self.assertLogs("src.editor", level="ERROR"):
            url = self.submit("Один")
            self.queue.close()
        self.assertEqual(self.client.get(url).json()["state"], "failed")
        self.assertFalse(self.calls)

    def test_screened_original_hidden_while_queued(self):
        self.screened_image()
        self.submit("Один")
        self.assertTrue(self.started.wait(1))
        second = self.submit("Два")
        del self.client.app.state.search.catalogue.items["visible"]
        with self.assertLogs("src.editor", level="ERROR"):
            self.release.set()
            self.queue.close()
        self.assertEqual(self.client.get(second).json()["state"], "failed")
        self.assertEqual(len(self.calls), 1)

    def test_failed_job_does_not_block_queue(self):
        with self.assertLogs(level="ERROR"):
            first = self.submit("Ошибка")
            second = self.submit("Дальше")
            self.release.set()
            self.wait_done(second)
        self.assertEqual(self.client.get(first).json()["state"], "failed")

    def test_vpysano_manifest_and_composite(self):
        def infer(cmd, **kwargs):
            tmp = Path(cmd[cmd.index("--output_dir") + 1])
            manifest = json.loads((tmp / "annotations.json").read_text())
            sample, = manifest["data_list"]
            self.assertTrue((tmp / sample["img_name"]).is_file())
            self.assertEqual(sample["annotations"], [{
                "text": "Привет", "polygon": [[10, 10], [89, 10], [89, 24], [10, 24]]
            }])
            Image.new("RGB", (512, 512), "white").save(tmp / "source_0.jpg")

        with TemporaryDirectory() as folder, patch("src.editor.subprocess.run", side_effect=infer):
            path = Path(folder) / "original.png"
            Image.new("RGB", (100, 50), "black").save(path)
            before = path.read_bytes()
            data = Vpysano()(path, Edit(**BODY))
            self.assertEqual(path.read_bytes(), before)
            with Image.open(io.BytesIO(data)) as result:
                self.assertEqual(result.format, "PNG")
                self.assertEqual(result.size, (100, 50))
                self.assertEqual(result.getbbox(), (10, 10, 90, 25))


class ParallelEditorTests(unittest.TestCase):
    def test_claim_once_fifo_capacity_and_shutdown(self):
        started = [threading.Event() for _ in range(4)]
        release = [threading.Event() for _ in range(4)]
        calls = []

        def generate(path, edit):
            index = int(edit.text)
            calls.append(index)
            started[index].set()
            release[index].wait(3)
            return edit.text.encode()

        generate.workers = 2
        queue = EditQueue(generate, capacity=4)
        self.addCleanup(queue.close)
        for event in release:
            self.addCleanup(event.set)

        def submit(index):
            return queue.submit("local.png", Edit(**{**BODY, "text": str(index)}))

        first = submit(0)
        self.assertTrue(started[0].wait(1))
        second = submit(1)
        self.assertTrue(started[1].wait(1))
        third, fourth = submit(2), submit(3)
        self.assertEqual(queue.read(first)["state"], "running")
        self.assertEqual(queue.read(second)["state"], "running")
        self.assertEqual(queue.read(third), {"state": "queued", "ahead": 2})
        with self.assertRaises(HTTPException) as error:
            submit(4)
        self.assertEqual(error.exception.status_code, 429)
        release[1].set()
        self.assertTrue(started[2].wait(1))
        self.assertEqual(queue.read(fourth), {"state": "queued", "ahead": 2})
        for event in release:
            event.set()
        queue.close()
        self.assertFalse(any(thread.is_alive() for thread in queue.threads))
        self.assertEqual(calls, [0, 1, 2, 3])
        for i, key in enumerate((first, second, third, fourth)):
            self.assertEqual(queue.read(key, result=True).body, str(i).encode())
        with self.assertRaises(HTTPException):
            submit(4)

    def test_worker_limit(self):
        for invalid in (0, 9, False, 1.5):
            with self.subTest(workers=invalid), self.assertRaises(ValueError):
                EditQueue(Vpysano(), workers=invalid)

    def test_cache_evicts_in_completion_order(self):
        release = threading.Event()
        second_finished = threading.Event()

        def generate(path, edit):
            if path == "slow.png":
                release.wait(3)
            if path == "third.png":
                second_finished.set()
            return b"png"

        queue = EditQueue(generate, workers=2, byte_limit=6)
        self.addCleanup(queue.close)
        self.addCleanup(release.set)
        first, second, third = [queue.submit(path, Edit(**BODY))
                                for path in ("slow.png", "fast.png", "third.png")]
        self.assertTrue(second_finished.wait(1))
        release.set()
        queue.close()
        self.assertEqual(queue.read(first)["state"], "done")
        self.assertEqual(queue.read(third)["state"], "done")
        with self.assertRaises(HTTPException) as error:
            queue.read(second)
        self.assertEqual(error.exception.status_code, 404)
