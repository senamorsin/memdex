"""Blind annotation with temporary stimuli, an in-process app and fake model replies."""

import base64
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from experiments.quality import generation_study, study_models

TOPICS = ("Сфера", "Куб", "Пирамида")
HUMAN = {"idea": (0, 1, 2), "final": (1, 2, 0), "flux": (2, 2, 2)}
MODEL = {"idea": (1, 2, 0), "final": (1, 1, 0), "flux": (2, 2, 2)}


class StudyServer(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "machine").mkdir()
        self.enterContext(patch.object(study_models, "TOPICS", TOPICS))
        # The ASGI entry point loads participant.json at import time. Execute a
        # private copy with a temporary root, leaving the real module untouched.
        spec = importlib.util.find_spec("experiments.quality.study_server")
        self.server = importlib.util.module_from_spec(spec)
        with (
            patch.object(generation_study, "ROOT", self.root),
            patch.object(generation_study, "TOPICS", TOPICS),
        ):
            spec.loader.exec_module(self.server)
        self.client = self.enterContext(TestClient(self.server.app))

    def render(self, i, *, draft=False):
        row = {
            "index": i,
            "topic": TOPICS[i - 1],
            "prompt": f"scene {i}",
            "flux_prompt": f"scene {i}. Ink.",
            "caption": f"подпись {i}",
        }
        if not draft:
            row["render_s"] = 1
            (self.root / f"{i:02}.png").write_bytes(f"finished {i}".encode())
            (self.root / f"{i:02}-bg.png").write_bytes(f"background {i}".encode())
        (self.root / f"{i:02}.json").write_text(json.dumps(row))
        return row

    def generate(self):
        return [self.render(i) for i in range(1, len(TOPICS) + 1)]

    def state(self):
        response = self.client.get("/api/state")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("no-store", response.headers["cache-control"])
        return response.json()

    def vote(self, token, score, status=200):
        reply = self.client.post("/api/vote", json={"id": token, "score": score})
        self.assertEqual(reply.status_code, status, reply.text)

    def vote_all(self, rows):
        for i, row in enumerate(rows):
            for task, scores in HUMAN.items():
                self.vote(self.server.key(row, task), scores[i])

    def judge(self, rows):
        for i, row in enumerate(rows):
            for task, scores in MODEL.items():
                path = study_models.path_for(self.root, row["index"], task)
                body = study_models.body_for(self.root, row, task)
                path.write_text(
                    json.dumps(
                        {
                            "input": study_models.signature(body),
                            "model": study_models.MODELS[task],
                            "result": {
                                "score": scores[i],
                                "evidence": f"private-{task}-{i}",
                            },
                        }
                    )
                )

    def test_new_stimuli_keep_prior_order_votes_and_block_boundaries(self):
        self.assertEqual(self.state()["items"], [])
        row = self.render(1)
        (self.root / "02.json").write_text("{")
        self.render(3, draft=True)
        first = self.state()
        self.assertEqual(first["ready"], 1)
        self.assertEqual([x["task"] for x in first["items"]], ["idea", "idea"])
        previous = [x["id"] for x in first["items"]]
        self.vote(previous[0], 0)
        self.vote(self.server.key(row, "final"), 2, 404)

        self.render(2, draft=True)
        items = self.state()["items"]
        self.assertEqual([x["task"] for x in items], ["idea"] * 3 + ["final"])
        self.assertEqual([x["id"] for x in items if x["id"] in previous], previous)
        self.assertEqual({x["id"]: x["score"] for x in items}[previous[0]], 0)
        self.render(2)
        self.render(3)
        complete = self.state()
        self.assertEqual(complete["ready"], 3)
        self.assertEqual(
            [x["task"] for x in complete["items"]],
            ["idea"] * 3 + ["final"] * 3 + ["flux"] * 3,
        )

    def test_blind_cards_only_show_their_own_stimuli(self):
        rows = self.generate()
        self.judge(rows)
        state = self.state()
        self.assertEqual(state["judged"], 9)
        self.assertIsNone(state["comparison"])
        self.assertNotIn("private-", json.dumps(state))
        cards = {item["id"]: item for item in state["items"]}
        self.assertEqual(len(cards), 9)
        for i, row in enumerate(rows, 1):
            idea, final, flux = (self.server.key(row, task) for task in HUMAN)
            self.assertEqual(
                cards[idea],
                {
                    "id": idea,
                    "task": "idea",
                    "score": None,
                    "topic": row["topic"],
                    "prompt": row["prompt"],
                    "caption": row["caption"],
                },
            )
            self.assertEqual(self.client.get("/image/" + idea).status_code, 404)
            for task, token, field, contents in (
                ("final", final, "topic", f"finished {i}"),
                ("flux", flux, "prompt", f"background {i}"),
            ):
                url = "/image/" + token
                self.assertEqual(
                    cards[token],
                    {
                        "id": token,
                        "task": task,
                        "score": None,
                        field: row[field],
                        "image": url,
                    },
                )
                self.assertEqual(self.client.get(url).content, contents.encode())
        self.assertEqual(self.client.get("/machine/01-idea.json").status_code, 404)
        self.vote_all(rows)
        self.assertIsNone(self.state()["comparison"])
        self.assertEqual(self.client.get("/api/export").status_code, 409)

    def test_votes_survive_reload_allow_edits_and_reject_invalid_submissions(self):
        self.generate()
        token = self.state()["items"][0]["id"]
        self.vote(token, 2)
        self.client = self.enterContext(TestClient(self.server.create_app(self.root)))
        self.assertEqual(self.state()["items"][0]["score"], 2)
        self.vote(token, 0)
        for score in (-1, 3, True, "2", 1.5, None):
            self.vote(token, score, 422)
        self.vote("0" * 24, 1, 404)
        forbidden = self.client.post(
            "/api/vote",
            json={"id": token, "score": 1},
            headers={"Origin": "https://another.example"},
        )
        self.assertEqual(forbidden.status_code, 403)
        self.assertEqual(self.client.post("/api/finish", json={}).status_code, 409)
        self.assertEqual(self.state()["items"][0]["score"], 0)
        self.assertEqual((self.root / "participant.json").stat().st_mode & 0o777, 0o600)

    def test_commit_is_final_and_waits_for_models_then_exports_exact_comparison(self):
        rows = self.generate()
        self.vote_all(rows)
        self.assertEqual(self.client.post("/api/finish", json={}).status_code, 200)
        self.client = self.enterContext(TestClient(self.server.create_app(self.root)))
        pending = self.state()
        self.assertTrue(pending["finished"])
        self.assertEqual(pending["items"], [])
        self.assertIsNone(pending["comparison"])
        self.assertEqual(self.client.get("/api/export").status_code, 409)
        self.vote(self.server.key(rows[0], "idea"), 2, 409)
        self.judge(rows)
        result = self.state()["comparison"]
        self.assertEqual(len(result["rows"]), len(rows))
        for i, entry in enumerate(result["rows"]):
            self.assertEqual(entry["topic"], TOPICS[i])
            for task in HUMAN:
                self.assertEqual(
                    entry[task],
                    {
                        "human": HUMAN[task][i],
                        "model": MODEL[task][i],
                        "evidence": f"private-{task}-{i}",
                    },
                )
        self.assertEqual(result["idea"]["total"], 3)
        self.assertEqual(result["idea"]["matrix"], [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        self.assertEqual(result["idea"]["exact"], 0)
        self.assertAlmostEqual(result["idea"]["mae"], 4 / 3)
        self.assertAlmostEqual(result["idea"]["kappa"], -0.5)
        self.assertEqual(result["final"]["exact"], 2)
        self.assertAlmostEqual(result["final"]["mae"], 1 / 3)
        self.assertAlmostEqual(result["final"]["kappa"], 0.5)
        self.assertEqual(result["flux"]["exact"], 3)
        self.assertIsNone(result["flux"]["kappa"])
        exported = self.client.get("/api/export")
        self.assertIn("attachment", exported.headers["content-disposition"])
        self.assertEqual(exported.json(), result)

    def test_changed_background_invalidates_cached_predictions(self):
        rows = self.generate()
        self.judge(rows)
        self.vote_all(rows)
        self.assertEqual(self.client.post("/api/finish", json={}).status_code, 200)
        (self.root / "02-bg.png").write_bytes(b"replacement")
        self.assertEqual(self.client.get("/api/state").status_code, 409)
        self.assertEqual(self.client.get("/api/export").status_code, 409)

    @patch("builtins.print")
    def test_model_requests_use_only_their_stimuli_and_cache_the_response(self, _):
        rows = self.generate()
        self.vote_all(rows)
        row = rows[0]
        for task, text, image in (
            (
                "idea",
                {"тема": TOPICS[0], "сцена": "scene 1", "подпись": "подпись 1"},
                None,
            ),
            ("final", {"тема": TOPICS[0]}, b"finished 1"),
            ("flux", {"заказ": "scene 1. Ink."}, b"background 1"),
        ):
            client = Mock()
            answer = json.dumps({"score": 1, "evidence": "test"})
            client.post.return_value.raise_for_status.return_value.json.return_value = {
                "choices": [{"message": {"content": answer}}]
            }
            study_models.label(client, self.root, row, task)
            study_models.label(client, self.root, row, task)
            client.post.assert_called_once()
            endpoint = study_models.VISION if image else study_models.QWEN
            self.assertEqual(client.post.call_args.args, (endpoint,))
            messages = client.post.call_args.kwargs["json"]["messages"]
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            content = messages[1]["content"]
            self.assertEqual(json.loads(content[-1]["text"]), text)
            self.assertEqual(len(content), 2 if image else 1)
            if image:
                url = content[0]["image_url"]["url"]
                self.assertEqual(base64.b64decode(url.split(",")[1]), image)
        (self.root / "01-bg.png").write_bytes(b"replacement")
        with self.assertRaises(RuntimeError):
            study_models.label(client, self.root, row, "flux")
        client.post.assert_called_once()

    def test_second_round_is_sealed_without_leaking_either_side(self):
        from experiments.quality import study_ballot

        records = self.generate()

        def start():
            self.client = self.enterContext(
                TestClient(self.server.create_app(self.root, assistant=True))
            )

        start()
        self.assertEqual(self.state()["round"], 2)
        self.vote_all(records)
        self.judge(records)
        self.assertEqual(self.state()["judged"], 0)
        self.assertIsNone(self.state()["comparison"])
        for row in records:
            for task in study_models.TASKS:
                card = study_ballot.stimulus(self.root, row, task)
                self.assertNotIn("score", card)
                self.assertNotIn("human", card)
                self.assertEqual("image" in card, task != "idea")
                self.assertEqual("prompt" in card, task != "final")
                self.assertEqual("topic" in card, task != "flux")
                self.assertEqual("caption" in card, task == "idea")
                mark = {"score": HUMAN[task][row["index"] - 1], "evidence": "sealed"}
                fingerprint = study_ballot.digest(card)
                study_ballot.commit(self.root, row, task, fingerprint, mark)
                with self.assertRaises(FileExistsError):
                    study_ballot.commit(self.root, row, task, fingerprint, mark)
        before = self.state()
        self.assertEqual(before["judged"], 9)
        self.assertIsNone(before["comparison"])
        self.assertNotIn("sealed", json.dumps(before))
        self.assertEqual(self.client.get("/api/export").status_code, 409)
        self.assertEqual(self.client.post("/api/finish", json={}).status_code, 200)
        result = self.state()["comparison"]
        self.assertEqual(result["idea"]["model"], "ChatGPT")
        self.assertEqual(result["idea"]["exact"], 3)
        self.assertEqual(result["qwen"]["idea"]["exact"], 0)
        self.assertEqual(result["rows"][0]["flux"]["evidence"], "sealed")
        self.assertEqual(self.client.get("/api/export").json(), result)
        (self.root / "01.png").write_bytes(b"changed")
        start()
        self.assertEqual(self.client.get("/api/export").status_code, 409)

    def test_independent_comparison_can_open_before_local_model_finishes(self):
        from experiments.quality import study_ballot

        records = self.generate()
        self.client = self.enterContext(
            TestClient(self.server.create_app(self.root, assistant=True))
        )
        self.vote_all(records)
        self.assertEqual(self.client.post("/api/finish", json={}).status_code, 200)
        for row in records:
            for task in study_models.TASKS:
                data = study_ballot.stimulus(self.root, row, task)
                self.assertIsNone(self.state()["comparison"])
                with self.assertRaises(ValueError):
                    study_ballot.commit(
                        self.root,
                        row,
                        task,
                        "changed",
                        {"score": 2, "evidence": "test"},
                    )
                study_ballot.commit(
                    self.root,
                    row,
                    task,
                    study_ballot.digest(data),
                    {"score": 2, "evidence": "test"},
                )
        self.assertNotIn("qwen", self.state()["comparison"])
        self.judge(records)
        self.assertIn("qwen", self.state()["comparison"])
