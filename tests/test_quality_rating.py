"""Exercise the rating service using only temporary, synthetic JPEGs and votes."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from experiments.quality_rating import create_app


class QualityRatingTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = root / "images"
        self.images.mkdir()
        self.manifest = root / "manifest.json"
        self.database = root / "ratings.sqlite3"
        items = []
        for number, split in enumerate(("train", "test"), start=123):
            image = self.images / f"{number}.jpg"
            color = "red" if split == "train" else "blue"
            Image.new("RGB", (16, 16), color).save(image)
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            items.append({"id": digest, "filename": image.name, "split": split})
        self.manifest.write_text(json.dumps({"version": 1, "items": items}))
        self.first, self.second = (item["id"] for item in items)

    def client(self):
        app = create_app(self.manifest, self.images, self.database)
        return TestClient(app, base_url="http://127.0.0.1")

    def state(self, client):
        response = client.get("/api/state")
        self.assertEqual(response.status_code, 200)
        items = response.json()["items"]
        self.assertCountEqual([row["id"] for row in items], [self.first, self.second])
        for row in items:
            self.assertNotIn("filename", row)
            self.assertNotIn("split", row)
        return {row["id"]: (row["answer"], row["revision"]) for row in items}

    def rate(self, client, answer, revision, status=200):
        payload = {"id": self.first, "answer": answer, "revision": revision}
        response = client.post(
            "/api/rate", headers={"X-Memdex": "rating"}, json=payload
        )
        self.assertEqual(response.status_code, status, response.text)
        if status == 200:
            self.assertEqual(response.json(), dict(payload, revision=revision + 1))

    def test_blind_state_and_image_access(self):
        with self.client() as client:
            self.assertEqual(
                self.state(client), {self.first: (None, 0), self.second: (None, 0)}
            )
            path = self.images / "123.jpg"
            url = f"/image/{self.first}"
            response = client.get(url)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/jpeg")
            self.assertIn("no-store", response.headers["cache-control"])
            self.assertEqual(response.content, path.read_bytes())
            for route in (
                "/manifest.json",
                "/ratings.sqlite3",
                "/images/123.jpg",
                "/image/123.jpg",
                "/image/" + "0" * 64,
            ):
                with self.subTest(route=route):
                    self.assertEqual(client.get(route).status_code, 404)
            # Substitution must be caught even if the original was already served.
            path.write_bytes((self.images / "124.jpg").read_bytes())
            self.assertEqual(client.get(url).status_code, 404)
            self.assertEqual(client.get(f"/image/{self.second}").status_code, 200)

    def test_manifest_rejects_duplicate_ids_and_paths(self):
        manifest = json.loads(self.manifest.read_text())
        first, second = manifest["items"]
        for invalid in (
            dict(second, id=first["id"]),
            dict(second, id="bad"),
            dict(second, filename="../124.jpg"),
        ):
            with self.subTest(invalid=invalid):
                manifest["items"] = [first, invalid]
                self.manifest.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    create_app(self.manifest, self.images, self.database)

    def test_stricter_recheck_hides_photos_without_creating_or_erasing_votes(self):
        from src.content_filter import VERSION

        with self.client() as client:
            self.rate(client, "fun_current", 0)
        stamp = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        permits = self.manifest.with_name("permits.json")
        data = {
            "version": VERSION,
            "rules": hashlib.sha256(
                Path("src/content_filter.py").read_bytes()
            ).hexdigest(),
            "allowed": {stamp: [self.second]},
        }
        permits.write_text(json.dumps(data))
        args = (self.manifest, self.images, self.database)
        with TestClient(create_app(*args, screening=permits)) as client:
            state = client.get("/api/state").json()
            self.assertEqual(state["withheld"], 1)
            self.assertEqual(state["withheld_rated"], 1)
            self.assertEqual([x["id"] for x in state["items"]], [self.second])
            self.assertEqual(client.get(f"/image/{self.first}").status_code, 404)
            self.assertEqual(client.get(f"/image/{self.second}").status_code, 200)
            self.rate(client, "flat_current", 1, 404)
        with self.client() as client:
            self.assertEqual(self.state(client)[self.first], ("fun_current", 1))
        with self.assertRaises(ValueError):
            create_app(*args, screening=permits, blind=True)
        for bad in [{"version": "bad"}, {"rules": "bad"}, {"allowed": {}}]:
            permits.write_text(json.dumps({**data, **bad}))
            with self.assertRaises(ValueError):
                create_app(*args, screening=permits)

    def test_edit_history_and_restart(self):
        answers = [
            ("fun_current", 1, 1),
            ("flat_current", 0, 1),
            ("fun_old", 1, 0),
            ("flat_old", 0, 0),
            ("fun_unsure", 1, None),
            ("flat_unsure", 0, None),
            ("skip", None, None),
        ]
        with self.client() as client:
            for revision, (answer, _, _) in enumerate(answers):
                self.rate(client, answer, revision)
            self.rate(client, "fun_current", 0, status=409)
        with self.client() as restarted:
            self.assertEqual(
                self.state(restarted),
                {self.first: ("skip", len(answers)), self.second: (None, 0)},
            )
            self.rate(restarted, "fun_current", len(answers))
        answers.append(("fun_current", 1, 1))
        with closing(
            sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)
        ) as db:
            rows = db.execute(
                "SELECT revision, answer, funny, current, saved_at, manifest_hash "
                "FROM votes WHERE id = ? ORDER BY revision",
                (self.first,),
            ).fetchall()
        self.assertEqual(
            [row[:4] for row in rows],
            [(i, *values) for i, values in enumerate(answers, 1)],
        )
        expected_hash = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        for *_, saved_at, manifest_hash in rows:
            self.assertEqual(manifest_hash, expected_hash)
            self.assertEqual(datetime.fromisoformat(saved_at).utcoffset(), timedelta(0))

    def test_flag_is_final_and_hides_image_after_restart(self):
        with self.client() as client:
            self.rate(client, "flag", 0)
            self.assertEqual(client.get(f"/image/{self.first}").status_code, 404)
        with self.client() as restarted:
            self.rate(restarted, "flat_old", 1, status=409)
            self.assertEqual(self.state(restarted)[self.first], ("flag", 1))
            self.assertEqual(restarted.get(f"/image/{self.first}").status_code, 404)

    def test_invalid_requests_leave_state_unchanged(self):
        vote = {"id": self.first, "answer": "fun_current", "revision": 0}
        with self.client() as client:
            before = self.state(client)
            for headers in ({}, {"X-Memdex": "wrong"}):
                result = client.post("/api/rate", headers=headers, json=vote)
                self.assertEqual(result.status_code, 403)
            for payload, status in (
                (dict(vote, id="0" * 64), 404),
                (dict(vote, answer="unknown"), 422),
                (dict(vote, revision=-1), 422),
                (dict(vote, revision=0.5), 422),
                (dict(vote, revision=False), 422),
                (dict(vote, split="test"), 422),
                ({"id": self.first, "answer": "skip"}, 422),
            ):
                with self.subTest(payload=payload):
                    response = client.post(
                        "/api/rate", headers={"X-Memdex": "rating"}, json=payload
                    )
                    self.assertEqual(response.status_code, status)
            self.assertEqual(self.state(client), before)
