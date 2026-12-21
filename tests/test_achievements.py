"""Authenticated challenges with a temporary account database and no models."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from src import accounts, achievements

API = "/api/achievements"
DUCK = "d7deda55a5f4f131e4aa98371"
PIZZA = "d71d8c409f4d34ee895eaec7d"
MOUSE = "d0a0a331bb53eb46c9cd3183c"
NEWTON = "da8968c62c51bb5ed0cb3ee7b"
BIRD = "ddd2da2d483798dbd4420e685"
PALINDROME = "А роза упала на лапу Азора!"


class AchievementTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "accounts.sqlite3"
        self.accounts = accounts.Accounts(self.path)
        with self.accounts.connection() as db:
            db.executemany(
                "INSERT INTO users VALUES (?, ?, ?, ?, ?)",
                [(i, f"user{i}", f"user{i}", b"", b"") for i in (1, 2)],
            )
        self.store = achievements.Achievements(self.accounts)
        self.clock = self.enterContext(patch("src.achievements.time")).time
        self.clock.return_value = 100

    def card(self, key, uid=1):
        return next(card for card in self.store.list(uid) if card["key"] == key)

    def test_only_activated_cards_count_and_secrets_stay_hidden(self):
        cards = self.store.list(1)
        self.assertEqual(len(cards), 11)
        self.assertFalse(any(c["active"] or c["image"] or c["hint"] for c in cards))
        serialized = json.dumps(cards, ensure_ascii=False)
        for hidden in (
            DUCK,
            MOUSE,
            PIZZA,
            NEWTON,
            BIRD,
            "🗿",
            "Рекурсия",
            "Вопросов нет",
            "Палиндром",
        ):
            self.assertNotIn(hidden, serialized)
        self.store.search(1, "🗿", [DUCK])
        self.store.download(1, DUCK)
        self.store.similar(1, "a", ["b"])
        self.store.edit(1, "old", None, "Вопросов нет", 95)
        self.store.search(1, "Ньютон гравитация", [NEWTON])
        self.store.open(1, NEWTON)
        self.store.search(1, "первый курс", [BIRD])
        self.store.open(1, BIRD)
        self.store.search(1, PALINDROME, [])
        for c in cards:
            self.store.activate(1, c["key"])
            if c["secret"]:
                secret = self.card(c["key"])
                self.assertEqual((secret["name"], secret["description"]), ("???", ""))
                self.assertTrue(secret["hint"])
        self.store.open(1, DUCK)
        self.store.search(1, "Ньютон гравитация", [NEWTON], started_at=99)
        self.store.open(1, NEWTON)
        self.store.search(1, "первый курс", [BIRD], started_at=99)
        self.store.open(1, BIRD)
        self.store.search(1, PALINDROME, [], started_at=99)
        self.store.image_search(1, [DUCK])
        self.store.saved(1, "old")
        self.store.search(1, "🗿", [DUCK], started_at=99)
        self.store.open(1, DUCK)
        self.store.similar(1, "a", ["b"], started_at=99)
        self.store.edit(1, "queued", None, "Вопросов нет", 99)
        self.assertFalse(any(c["progress"] for c in self.store.list(1)))

    def test_existing_eight_earned_cards_survive_with_new_challenges_inactive(self):
        old = (
            "agent",
            "forbidden",
            "memory",
            "rabbit",
            "designer",
            "secret1",
            "secret2",
            "secret3",
        )
        with self.accounts.connection() as db:
            db.executemany(
                "INSERT INTO achievements(user_id,key,activated_at,progress) VALUES (1,?,90,?)",
                [(key, achievements.CHALLENGES[key].goal) for key in old],
            )
        self.store = achievements.Achievements(accounts.Accounts(self.path))
        for key in old:
            self.assertTrue(self.card(key)["earned"])
        for key in ("precision", "double", "secret4"):
            self.assertFalse(self.card(key)["earned"] or self.card(key)["active"])

    def test_precision_requires_two_words_and_opening_top_three(self):
        self.store.activate(1, "precision")
        self.assertEqual(self.card("precision")["image"], "/image/" + NEWTON)
        for q in ("Ньютон", "Ньютон и гравитация", "Ньютон 1", "?!"):
            self.store.search(1, q, [NEWTON])
            self.store.open(1, NEWTON)
            self.assertFalse(self.card("precision")["earned"])
        self.assertTrue(self.card("precision")["hint"])
        self.store.search(1, "Ньютон гравитация", ["x"] * 3 + [NEWTON])
        self.store.open(1, NEWTON)
        self.assertFalse(self.card("precision")["earned"])
        self.store.search(1, "Ньютон, гравитация!", ["x"] * 2 + [NEWTON])
        self.store.open(1, "x")
        self.assertFalse(self.card("precision")["earned"])
        self.store.open(1, NEWTON)
        self.assertTrue(self.card("precision")["earned"])

    def test_double_requires_two_ordered_searches_and_distinct_opens(self):
        self.store.activate(1, "double")
        self.store.activate(2, "double")
        self.assertEqual(self.card("double")["image"], "/image/" + BIRD)
        for q in ("птица с множеством глаз", "курс КУРС курс", "в поисках"):
            self.store.search(1, q, [BIRD])
            self.store.open(1, BIRD)
            self.assertEqual(self.card("double")["progress"], 0)
        self.store.search(1, "первый курс", ["x"] * 6 + [BIRD])
        self.store.open(1, BIRD)
        self.assertEqual(self.card("double")["progress"], 0)
        self.store.search(1, "первый курс в поисках аудитории", ["x"] * 5 + [BIRD])
        self.clock.return_value = 110
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda _: self.store.open(1, BIRD), range(2)))
        self.store = achievements.Achievements(accounts.Accounts(self.path))
        self.store.activate(1, "double")
        self.store.search(1, "птица с множеством глаз", [BIRD], started_at=109)
        self.store.open(1, BIRD)
        self.assertEqual(self.card("double")["progress"], 1)
        for q in (
            "птица в аудиториях",
            "первая птица",
            "птица в поиске",
            "птица на курсе",
        ):
            self.store.search(1, q, [BIRD])
            self.store.open(1, BIRD)
            self.assertEqual(self.card("double")["progress"], 1)
        self.store.search(1, "птица с множеством глаз", ["x"] * 6 + [BIRD])
        self.store.open(1, BIRD)
        self.assertFalse(self.card("double")["earned"])
        self.store.search(1, "птица с множеством глаз", [BIRD])
        self.store.similar(1, "x", [BIRD])
        self.store.open(1, BIRD)
        self.assertFalse(self.card("double")["earned"])
        self.store.search(1, "птица с множеством глаз", ["x"] * 5 + [BIRD])
        self.store.open(2, BIRD)
        self.assertEqual(self.card("double", 2)["progress"], 0)
        self.store.open(1, BIRD)
        self.assertTrue(self.card("double")["earned"])

    def test_hidden_palindrome_ignores_case_spaces_and_punctuation(self):
        self.store.activate(1, "secret4")
        self.assertNotIn(
            PALINDROME, json.dumps(self.card("secret4"), ensure_ascii=False)
        )
        for q in ("топ пот", "Аргентина манит", "1234 4321", "топоттопот"):
            self.store.search(1, q, [])
            self.assertFalse(self.card("secret4")["earned"])
        self.store.search(1, PALINDROME, [])
        self.assertEqual(self.card("secret4")["name"], "Палиндром")

    def test_agent_latest_twelve_results_open_and_persistence(self):
        self.store.activate(1, "agent")
        self.store.activate(2, "agent")
        self.store.search(1, "утка", ["x"] * 12 + [DUCK])
        self.store.open(1, DUCK)
        self.assertFalse(self.card("agent")["earned"])
        self.store.search(1, "утка", [DUCK], started_at=101)
        self.store.search(1, "другое", ["x"], started_at=103)
        self.store.search(1, "утка", [DUCK], started_at=102)
        self.store.open(1, DUCK)
        self.assertFalse(self.card("agent")["earned"])
        self.store.search(1, "утка", ["x"] * 11 + [DUCK], started_at=104)
        self.store.open(1, "x")
        self.store.open(2, DUCK)
        self.assertFalse(self.card("agent")["earned"])
        self.store.open(1, DUCK)
        self.store = achievements.Achievements(accounts.Accounts(self.path))
        self.store.activate(1, "agent")
        self.assertTrue(self.card("agent")["earned"])
        self.assertFalse(self.card("agent")["active"])
        self.assertIsNone(self.card("agent")["image"])
        self.assertFalse(self.card("agent", 2)["earned"])

    def test_hints_after_three_misses_and_memory_replay(self):
        keys = ("agent", "forbidden", "memory")
        for key in keys:
            self.store.activate(1, key)
        self.assertEqual(self.card("memory")["seconds_left"], 7)
        self.assertEqual(self.card("memory")["image"], "/image/" + MOUSE)
        self.clock.return_value = 106.9
        self.assertEqual(self.card("memory")["seconds_left"], 1)
        self.store.search(1, "мышь", [MOUSE])
        self.clock.return_value = 107
        self.store.open(1, MOUSE)
        self.assertFalse(self.card("memory")["earned"])
        self.assertIsNone(self.card("memory")["image"])
        self.assertNotIn(MOUSE, json.dumps(self.store.list(1)))
        self.store.search(1, "пусто", [])
        self.assertFalse(any(self.card(k)["hint"] for k in keys))
        self.store.search(1, "пусто", [])
        self.assertIsNone(self.card("memory")["hint"])
        self.store.search(1, "пусто", [])
        self.assertTrue(all(self.card(k)["hint"] for k in keys))
        self.store.search(1, "мышь", [MOUSE])
        self.store.activate(1, "memory")
        self.assertEqual(self.card("memory")["seconds_left"], 7)
        self.clock.return_value = 114
        self.store.open(1, MOUSE)
        self.assertFalse(self.card("memory")["earned"])
        self.store.search(1, "мышь", [MOUSE])
        self.store.open(1, MOUSE)
        self.assertTrue(self.card("memory")["earned"])

    def test_forbidden_checks_russian_word_forms_only(self):
        self.store.activate(1, "forbidden")
        for word in (
            "КОТ",
            "котами",
            "кошек",
            "кошкой",
            "Котёнка",
            "котенок",
            "котята",
        ):
            self.store.search(1, f"пицца, «{word}»!", [PIZZA])
            self.store.open(1, PIZZA)
            self.assertFalse(self.card("forbidden")["earned"], word)
        self.store.search(1, "который кусок пиццы", [PIZZA])
        self.store.open(1, PIZZA)
        self.assertTrue(self.card("forbidden")["earned"])

    def test_withdrawn_target_stays_hidden_and_unavailable(self):
        catalogue = SimpleNamespace(items={DUCK: None})
        self.store = achievements.Achievements(self.accounts, catalogue=catalogue)
        self.store.activate(1, "agent")
        self.store.search(1, "утка", [DUCK])
        del catalogue.items[DUCK]
        self.assertIsNone(self.card("agent")["image"])
        self.assertFalse(self.card("agent")["active"])
        self.store.open(1, DUCK)
        self.assertFalse(self.card("agent")["earned"])

    def test_switching_search_mode_invalidates_previous_candidates(self):
        self.store.activate(1, "agent")
        self.store.search(1, "утка", [DUCK])
        self.store.image_search(1, [DUCK])
        self.store.open(1, DUCK)
        self.assertFalse(self.card("agent")["earned"])
        self.store.search(1, "утка", [DUCK])
        self.store.similar(1, "another", [DUCK])
        self.store.open(1, DUCK)
        self.assertFalse(self.card("agent")["earned"])

    def test_rabbit_requires_an_unbroken_chain_of_distinct_neighbors(self):
        self.store.activate(1, "rabbit")
        self.store.similar(1, "a", ["b"])
        self.store.similar(1, "b", ["a", "c"])
        self.assertEqual(self.card("rabbit")["progress"], 2)
        self.store.similar(1, "a", ["b"])
        self.assertEqual(self.card("rabbit")["progress"], 1)
        self.store.similar(1, "c", ["b"])
        self.assertEqual(self.card("rabbit")["progress"], 1)
        self.store.search(1, "поиск", ["b"])
        self.assertEqual(self.card("rabbit")["progress"], 0)
        for i in range(5):
            self.store.similar(1, str(i), [str(i + 1)])
            self.assertEqual(self.card("rabbit")["progress"], i + 1)
        self.assertTrue(self.card("rabbit")["earned"])

    def test_secrets_are_independent_and_require_exact_actions(self):
        self.store.activate(1, "secret1")
        self.store.search(1, "мем 🗿", [])
        self.assertFalse(self.card("secret1")["earned"])
        self.store.search(1, " 🗿 ", [])
        self.assertEqual(self.card("secret1")["name"], "Сигма")
        self.store.activate(1, "secret2")
        self.store.activate(2, "secret2")
        self.store.download(1, "a")
        self.store.download(1, "b")
        self.store.image_search(1, ["b"], started_at=99)
        self.store.image_search(1, ["c", "a"])
        self.store.image_search(2, ["a"])
        self.assertFalse(self.card("secret2")["earned"])
        self.assertFalse(self.card("secret2", 2)["earned"])
        self.store.image_search(1, ["a"])
        self.assertEqual(self.card("secret2")["name"], "Рекурсия")
        self.store.activate(1, "secret3")
        self.store.edit(1, "one", None, "Больше вопросов нет!", 101)
        self.assertFalse(self.card("secret3")["earned"])
        self.store.edit(1, "two", None, "«ВОПРОСОВ — нет!»", 102)
        self.assertEqual(self.card("secret3")["name"], "Защита прошла успешно")

    def test_designer_requires_two_linked_edits_and_saving_the_right_job(self):
        self.store.activate(1, "designer")
        self.store.activate(2, "designer")
        self.store.edit(1, "before", None, "текст", 99)
        self.store.edit(1, "one", "before", "текст", 100)
        self.store.edit(1, "separate", None, "текст", 101)
        self.store.edit(2, "foreign", "one", "текст", 102)
        self.store.saved(2, "foreign")
        self.assertEqual(self.card("designer", 2)["progress"], 1)
        self.assertEqual(self.card("designer")["progress"], 1)
        self.store.edit(1, "two", "one", "текст", 103)
        self.store.saved(1, "one")
        self.store.saved(2, "two")
        self.assertEqual(self.card("designer")["progress"], 2)
        self.store.saved(1, "two")
        self.assertTrue(self.card("designer")["earned"])
        self.assertFalse(self.card("designer", 2)["earned"])

    def test_no_plaintext_search_edit_or_job_token_and_no_lost_updates(self):
        for key in ("agent", "designer"):
            self.store.activate(1, key)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(
                pool.map(lambda _: self.store.search(1, "личный запрос", []), range(6))
            )
        self.assertTrue(self.card("agent")["hint"])
        self.store.edit(1, "sensitive-job", None, "личная правка", 110)
        with self.accounts.connection() as db:
            dump = "\n".join(db.iterdump())
        for secret in ("личный запрос", "личная правка", "sensitive-job"):
            self.assertNotIn(secret, dump)

    def test_api_checks_authentication_visibility_and_search_origin(self):
        from src.api import app

        catalogue = SimpleNamespace(items={DUCK: None})
        search = SimpleNamespace(
            catalogue=catalogue,
            meta={"scope": "full"},
            search=lambda query, mode, k: [DUCK],
            details=lambda key, mode: {"id": key},
        )
        self.store = achievements.Achievements(self.accounts, catalogue=catalogue)
        state = SimpleNamespace(
            accounts=self.accounts, achievements=self.store, search=search
        )
        self.enterContext(patch.object(app, "state", state))
        # Entering TestClient as a context manager would start the real models.
        client = TestClient(app)
        self.addCleanup(client.close)
        client.headers["X-Memdex"] = "1"
        self.assertEqual(client.get(API).status_code, 401)
        self.assertEqual(client.post(API + "/agent/activate").status_code, 401)
        profile = client.post(
            "/api/account/register",
            json={"username": "Пользователь", "password": "Пароль123"},
        ).json()
        uid = profile["user"]["id"]
        client.headers["X-Memdex-User"] = str(uid)
        self.assertEqual(
            client.get(API).json()["achievements"], profile["achievements"]
        )
        self.assertEqual(client.post(API + "/bogus/activate").status_code, 404)
        self.assertEqual(client.post(API + "/memory/activate").status_code, 404)
        self.assertEqual(client.post(API + "/agent/activate").status_code, 200)
        for action in ("/download", "/open"):
            self.assertEqual(
                client.post(API + action, json={"id": "missing"}).status_code, 404
            )
            self.assertEqual(
                client.post(API + action, json={"id": DUCK}).status_code, 200
            )
        for origin in ("api", "example", "navigation", "retry", "switch", "typed"):
            headers = {"X-Memdex-User": "999"} if origin == "typed" else {}
            r = client.get(
                "/api/search", params={"q": "утка", "origin": origin}, headers=headers
            )
            self.assertEqual(r.json()["items"], [{"id": DUCK}])
            self.assertNotIn("achievements", r.json())
        client.post(API + "/open", json={"id": DUCK})
        self.assertFalse(self.card("agent", uid)["earned"])
        typed = client.get("/api/search", params={"q": "утка", "origin": "typed"})
        self.assertIn("achievements", typed.json())
        self.assertFalse(self.card("agent", uid)["earned"])
        result = client.post(API + "/open", json={"id": DUCK})
        self.assertEqual(result.headers["cache-control"], "private, no-store")
        self.assertEqual(
            result.json()["achievements"],
            client.get("/api/account").json()["achievements"],
        )
        self.assertTrue(self.card("agent", uid)["earned"])
