"""Only synthetic reviews. The running study and live search are never modified."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

MODELLING = importlib.util.find_spec("sklearn") is not None
if MODELLING:
    from experiments.quality.tail import create_app, draw


@unittest.skipUnless(MODELLING, "Optional modelling libraries required")
class Tail(unittest.TestCase):
    def test_protect_prior_yes_and_match_counts(self):
        scores = {str(i): i for i in range(10)}
        prior = {"0": [0, 1], "1": [0], "4": [0], "6": [1]}
        arms = draw(scores, scores, prior, size=2)
        self.assertEqual(arms, draw(scores, reversed(scores), prior, size=2))
        self.assertEqual({k for k in arms if arms[k] == "bottom"}, {"1", "2"})
        self.assertEqual(arms["4"], "control")
        self.assertEqual(len(arms), 4)
        self.assertFalse({"0", "6"} & arms.keys())
        del prior["4"]
        with self.assertRaises(ValueError):
            draw(scores, scores, prior, size=2)

    def test_local_only_blinding_progress_revision_and_reports(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = {}
        for i in range(4):
            raw = f"test{i}".encode()
            key = hashlib.sha256(raw).hexdigest()
            files[key] = root / key
            files[key].write_bytes(raw)
        arms = dict(zip(files, ["bottom", "control"] * 2, strict=True))

        def client():
            return self.enterContext(
                TestClient(create_app(arms, files, root / "test.db"))
            )

        c = client()
        self.assertEqual(
            c.get("/", headers={"Host": "external.invalid"}).status_code, 400
        )
        reply = c.get("/api/state")
        for value in [*files, "control", "bottom"]:
            self.assertNotIn(value, reply.text)
        items = reply.json()["items"]
        card = items[0]["id"]
        self.assertEqual(c.get("/image/" + card).status_code, 200)
        self.assertEqual(c.get("/image/" + next(iter(files))).status_code, 404)

        def post(i, answer, revision=0, header=True):
            return c.post(
                "/api/rate",
                headers={"X-Memdex": "rating"} if header else {},
                json={"id": items[i]["id"], "answer": answer, "revision": revision},
            )

        self.assertEqual(post(0, "keep", header=False).status_code, 403)
        self.assertEqual(post(0, "fun_unsure").status_code, 422)
        for i, answer in enumerate(["keep", "omit", "flag", "skip"]):
            self.assertIsNone(c.get("/api/state").json()["summary"])
            self.assertEqual(post(i, answer).json()["answer"], answer)
        self.assertEqual(post(0, "omit").status_code, 409)
        self.assertEqual(post(2, "keep", 1).status_code, 409)
        self.assertEqual(c.get("/image/" + items[2]["id"]).status_code, 404)
        self.assertEqual(post(3, "omit", 1).status_code, 200)
        result = client().get("/api/state").json()["summary"]
        self.assertEqual(result["bottom"], {"keep": 1, "omit": 0, "flag": 1, "skip": 0})
        self.assertEqual(result["control"]["omit"], 2)
