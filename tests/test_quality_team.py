"""Private invite checks. All writes go to a disposable database."""

import hashlib
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

from experiments.quality.team import Study, organizer_app, participant_app


class TeamTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.home / "db"
        files = {}
        for i in range(6):
            path = self.home / f"{i}.jpg"
            content = f"synthetic {i}".encode()
            path.write_bytes(content)
            files[hashlib.sha256(content).hexdigest()] = str(path)
        keys = list(files)
        self.manifest = {"people": [[keys[0], k] for k in keys[1:]], "files": files}
        self.study = Study(self.manifest, self.db)
        self.c = self.enterContext(TestClient(participant_app(self.study)))
        self.admin = self.enterContext(
            TestClient(
                organizer_app(self.study, "192.168.1.34"),
                base_url="http://127.0.0.1:8738",
            )
        )
        self.links = [urlsplit(r["url"]).path for r in self.panel()]
        self.headers = {"X-Memdex": "rating"}

    def panel(self):
        return self.admin.get("/api/team").json()["participants"]

    def item(self, i, index=0):
        return self.c.get(self.links[i] + "api/state").json()["items"][index]

    def submit(self, i, vote, revision=0, index=0):
        data = {"id": self.item(i, index)["id"], "revision": revision, "answer": vote}
        return self.c.post(
            self.links[i] + "api/rate", json=data, headers=self.headers
        ).status_code

    def test_isolation_and_resumption(self):
        answers = ["fun_current", "flat_old", "fun_old", "flat_current", "flat_unsure"]
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.assertEqual(list(pool.map(self.submit, range(5), answers)), [200] * 5)
        self.assertEqual([self.item(i)["answer"] for i in range(5)], answers)
        self.assertEqual(self.submit(1, "fun_old"), 409)
        self.assertEqual(self.submit(1, "fun_old", 1), 200)
        self.assertEqual(self.submit(2, "skip", index=1), 200)
        self.assertEqual([r["rated"] for r in self.panel()], [1] * 5)
        self.assertEqual(self.panel()[2]["skipped"], 1)
        self.assertEqual(
            Study(self.manifest, self.db).state(self.study.tokens[2])["items"][0],
            self.item(1),
        )
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM latest_votes").fetchone()[0], 6
            )
            self.assertEqual(db.execute("SELECT COUNT(*) FROM votes").fetchone()[0], 7)
            self.assertEqual(
                db.execute(
                    "SELECT funny,current FROM latest_votes WHERE person=5"
                ).fetchone(),
                (0, None),
            )
        self.manifest["people"].reverse()
        with self.assertRaises(ValueError):
            Study(self.manifest, self.db)

    def test_access(self):
        self.assertEqual(len(set(self.links)), 5)
        self.assertEqual(
            self.admin.get("/api/team", headers={"Host": "192.168.1.34"}).status_code,
            400,
        )
        self.assertTrue(self.admin.get("/qr/1.png").content.startswith(b"\x89PNG"))
        self.assertEqual(self.admin.get("/qr/6.png").status_code, 404)
        for path in [
            "/api/team",
            "/api/state",
            "/qr/1.png",
            "/r/wrong/api/state",
            "/openapi.json",
            "/assets/team.js",
            "/manifest.json",
            "/r/wrong/",
        ]:
            self.assertEqual(self.c.get(path).status_code, 404)
        self.assertEqual(len({self.item(i)["id"] for i in range(5)}), 5)
        invite = self.links[0]
        self.assertEqual(self.c.get(invite).headers["referrer-policy"], "no-referrer")
        self.assertNotIn(str(self.home), self.c.get(invite + "api/state").text)
        data = {"answer": "fun_old", "id": self.item(1, 1)["id"], "revision": 0}
        self.assertEqual(self.c.post(invite + "api/rate", json=data).status_code, 403)
        self.assertEqual(
            self.c.post(
                invite + "api/rate", json=data, headers=self.headers
            ).status_code,
            404,
        )
        self.assertEqual(self.c.get(invite + "image/" + data["id"]).status_code, 404)

    def test_reports_and_changed_bytes(self):
        url = self.links[0] + "image/" + self.item(0)["id"]
        self.assertEqual(self.c.get(url).content, b"synthetic 0")
        self.assertEqual(self.submit(2, "flag"), 200)
        self.assertEqual(self.submit(0, "flat_old"), 409)
        self.assertEqual(self.c.get(url).status_code, 404)
        self.assertTrue(all(r["flagged"] == 1 for r in self.panel()))
        self.assertEqual(self.item(1)["answer"], "flag")
        (self.home / "1.jpg").write_bytes(b"changed")
        self.assertEqual(
            self.c.get(self.links[0] + "image/" + self.item(0, 1)["id"]).status_code,
            404,
        )
