"""Exercise the local review app only in a temporary directory."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient


@unittest.skipUnless(
    Path("data/full/memes.parquet").is_file(), "Meme corpus unavailable"
)
class HumorAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.humor import CRITERIA, create_app, prepare

        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        folder = Path(cls.temp.name)
        prepare(folder)
        cls.codes = {str(n): str(123450 + n) for n in range(1, 6)}
        cls.keys = list(CRITERIA)
        cls.client = TestClient(create_app(folder, cls.codes))
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def auth(self, number=1):
        return {"X-Participant-Code": self.codes[str(number)]}

    def item(self, section, position):
        response = self.client.get(
            f"/api/sections/{section}", headers=self.auth(section)
        )
        self.assertEqual(response.status_code, 200)
        return next(x for x in response.json()["items"] if x["position"] == position)

    def payload(self, item, value=None):
        return {
            "id": item["id"],
            "version": item["version"],
            "scores": dict.fromkeys(self.keys, value),
            "notes": {},
            "explanation": "",
        }

    def test_public_sections_and_private_access(self):
        response = self.client.get("/api/sections")
        self.assertEqual(response.status_code, 200)
        sections = response.json()
        self.assertEqual({s["number"] for s in sections}, set(range(1, 6)))
        self.assertTrue(all(set(s) == {"number", "done"} for s in sections))
        self.assertEqual(len(self.keys), 8)
        orders = []
        for number in range(1, 6):
            response = self.client.get(
                f"/api/sections/{number}", headers=self.auth(number)
            )
            self.assertEqual(response.status_code, 200)
            section = response.json()
            self.assertEqual(section["number"], number)
            items = section["items"]
            self.assertEqual(len(items), 50)
            self.assertEqual([x["position"] for x in items], list(range(1, 51)))
            orders.append(tuple(x["id"] for x in items))
        self.assertEqual(len(set(orders[0])), 50)
        self.assertTrue(all(set(order) == set(orders[0]) for order in orders))
        self.assertEqual(len(set(orders)), 5)
        for headers in ({}, {"X-Participant-Code": "wrong"}, self.auth(2)):
            self.assertEqual(
                self.client.get("/api/sections/1", headers=headers).status_code, 403
            )
            self.assertEqual(
                self.client.put(
                    "/api/sections/1/1", headers=headers, json={}
                ).status_code,
                403,
            )

    def test_initial_item_and_image(self):
        item = self.item(1, 1)
        self.assertTrue(item["id"])
        self.assertEqual(item["version"], 0)
        self.assertEqual(item["scores"], dict.fromkeys(self.keys))
        self.assertIsInstance(item["notes"], dict)
        self.assertEqual(item["explanation"], "")
        self.assertFalse(item["complete"])
        self.assertTrue(item["image"].startswith("images/"))
        response = self.client.get("/" + item["image"])
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("image/"))
        self.assertGreater(len(response.content), 0)

    def test_save_idempotency_and_conflict(self):
        item = self.item(2, 1)
        payload = self.payload(item, 7)
        payload["notes"] = {self.keys[0]: "заметка"}
        payload["explanation"] = "объяснение"
        url = "/api/sections/2/1"
        first = self.client.put(url, headers=self.auth(2), json=payload)
        self.assertEqual(first.status_code, 200)
        saved = first.json()
        self.assertEqual(saved["version"], item["version"] + 1)
        self.assertEqual(saved["scores"], payload["scores"])
        self.assertEqual(saved["notes"], payload["notes"])
        self.assertEqual(saved["explanation"], payload["explanation"])
        self.assertTrue(saved["complete"])
        repeat = self.client.put(url, headers=self.auth(2), json=payload)
        self.assertEqual(repeat.status_code, 200)
        self.assertEqual(repeat.json()["version"], saved["version"])
        conflict = dict(payload, explanation="другое значение")
        self.assertEqual(
            self.client.put(url, headers=self.auth(2), json=conflict).status_code, 409
        )
        self.assertEqual(self.item(2, 1)["explanation"], payload["explanation"])
        other = self.client.get("/api/sections/5", headers=self.auth(5)).json()["items"]
        same = next(x for x in other if x["id"] == item["id"])
        self.assertEqual(same["version"], 0)
        self.assertFalse(same["complete"])

    def test_partial_and_validation(self):
        item = self.item(3, 1)
        payload = self.payload(item)
        payload["scores"][self.keys[0]] = 0
        response = self.client.put(
            "/api/sections/3/1", headers=self.auth(3), json=payload
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["complete"])
        self.assertEqual(response.json()["scores"][self.keys[0]], 0)
        item = self.item(4, 1)
        good = self.payload(item, 10)
        bad = [
            dict(good, scores={**good["scores"], self.keys[0]: x})
            for x in (-1, 11, 1.5, True, "5")
        ]
        bad += [
            dict(good, scores={**good["scores"], "unknown": 5}),
            dict(good, notes={"unknown": "x"}),
            dict(good, notes={self.keys[0]: "x" * 1001}),
            dict(good, explanation="x" * 2001),
        ]
        for payload in bad:
            with self.subTest(payload=payload):
                self.assertIn(
                    self.client.put(
                        "/api/sections/4/1", headers=self.auth(4), json=payload
                    ).status_code,
                    (400, 404, 422),
                )
        wrong_id = self.client.put(
            "/api/sections/4/1", headers=self.auth(4), json=dict(good, id="wrong")
        )
        self.assertIn(wrong_id.status_code, (400, 404, 409, 422))
        self.assertEqual(self.item(4, 1)["version"], item["version"])


if __name__ == "__main__":
    unittest.main()
