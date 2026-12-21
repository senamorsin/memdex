import io
import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.editor import Edit, EditQueue, Vpysano, router

BODY = dict(text="Привет", left=.1, top=.2, right=.9, bottom=.5)


class EditorIntegrationTests(unittest.TestCase):
    def test_application_lifespan_and_routes(self):
        from src.api import app

        with patch("src.api.Search") as search, patch("src.api.SearchLog"), patch("src.api.Vpysano") as model:
            search.return_value.catalogue.items = {"visible": None}
            model.return_value.configured = False
            with TestClient(app) as client:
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

    def test_age_restricted_job_requires_adult_session_for_result(self):
        state = self.client.app.state
        state.search.adult_view = SimpleNamespace(
            catalogue=SimpleNamespace(items={"aged": None}),
            records={"aged": {"image_path": "aged.png"}},
        )
        self.release.set()
        path = "/api/meme/aged/edits"
        self.assertEqual(self.client.post(path, json=BODY).status_code, 404)
        self.client.cookies.set("memdex_age", "adult")
        url = "/api/edits/" + self.client.post(path, json=BODY).json()["job"]
        self.wait_done(url)
        self.assertTrue(self.client.get(url).json()["adult"])
        self.assertEqual(self.client.get(url + "/result").status_code, 200)
        self.client.cookies.clear()
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get(url + "/result").status_code, 404)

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
        post = self.client.post
        for changes in (dict(text=" "), dict(text="a\nb"), dict(text="а"*65),
                        dict(left=.99), dict(top=-.1), dict(bottom=2)):
            self.assertEqual(post("/api/meme/visible/edits", json={**BODY, **changes}).status_code, 422)
        for key in ("hidden", "unknown"):
            self.assertEqual(post(f"/api/meme/{key}/edits", json=BODY).status_code, 404)
        self.queue.generate.configured = False
        self.assertEqual(post("/api/meme/visible/edits", json=BODY).status_code, 503)
        self.assertFalse(self.calls)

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
