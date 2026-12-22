"""Moderator rights and catalogue exclusions with temporary accounts only."""

import io
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import accounts
from src import catalogue_admin as admin


class Visibility:
    def __init__(self):
        self.items = {"a": None, "b": None}
        self.aliases = {"old": "a", "removed": "unapproved"}
        self.lock = threading.RLock()
        self.catalogue = SimpleNamespace(aliases=self.aliases)
        self.publish(set())

    def publish(self, hidden):
        self.hidden = {self.aliases.get(k, k) for k in hidden}
        self.catalogue.items = {
            k: v for k, v in self.items.items() if k not in self.hidden
        }


class Moderation(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = accounts.Accounts(root / "private" / "accounts.sqlite3")
        self.visibility = Visibility()
        app = FastAPI()
        app.include_router(accounts.router)
        app.include_router(admin.router)
        app.state.accounts = self.store
        app.state.search = SimpleNamespace(
            visibility=self.visibility,
            catalogue=self.visibility.catalogue,
            meta={"scope": "full"},
        )
        self.client = self.enterContext(TestClient(app))
        self.client.headers.update({"X-Memdex": "1", "Origin": "http://testserver"})

    def register(self):
        response = self.client.post(
            "/api/account/register",
            json={"username": "Ёжик", "password": "temporary123"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("can_moderate", response.json())
        self.uid = response.json()["user"]["id"]
        self.client.headers["X-Memdex-User"] = str(self.uid)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            admin.main([*args, "--db", str(self.store.path)])

    def test_guest_user_revocation_and_existing_user_only(self):
        path = "/api/catalogue/a"
        self.assertNotIn("can_moderate", self.client.get("/api/account").json())
        self.assertEqual(self.client.delete(path).status_code, 401)
        with self.assertRaises(SystemExit):
            self.cli("grant", "--username", "Ёжик")
        self.register()
        for action in (self.client.delete, self.client.put):
            response = action(path)
            self.assertEqual(response.status_code, 403)
            self.assertIn("no-store", response.headers["cache-control"])
        self.assertEqual(self.client.delete("/api/catalogue/missing").status_code, 403)
        with self.assertRaises(SystemExit):
            self.cli("grant", "--uid", "900000")
        self.cli("grant", "--username", " е\u0308ЖИК ")
        self.cli("grant", "--uid", str(self.uid))
        profile = self.client.get("/api/account").json()
        self.assertIs(profile["can_moderate"], True)
        self.assertEqual(set(profile["user"]), {"id", "username"})
        self.cli("revoke", "--uid", str(self.uid))
        self.assertNotIn("can_moderate", self.client.get("/api/account").json())
        self.assertEqual(self.client.delete(path).status_code, 403)
        self.assertEqual(admin.hidden(self.store, "full"), set())

    def test_guarded_known_group_only(self):
        self.register()
        admin.set_role(self.store, True, uid=self.uid)
        for headers, status in [
            ({"Origin": "https://other.invalid"}, 403),
            ({"X-Memdex": "0"}, 403),
            ({"X-Memdex-User": "12345"}, 409),
        ]:
            for method in (self.client.delete, self.client.put):
                response = method("/api/catalogue/a", headers=headers)
                self.assertEqual(response.status_code, status)
        for key in ("unapproved", "removed", "unknown"):
            for method in (self.client.delete, self.client.put):
                self.assertEqual(method(f"/api/catalogue/{key}").status_code, 404)
        self.assertEqual(admin.hidden(self.store, "full"), set())

    def test_idempotent_restore_preserves_favorites_and_scope(self):
        self.register()
        admin.set_role(self.store, True, uid=self.uid)
        self.client.put("/api/account/favorites/old")
        for key in ("old", "a"):
            response = self.client.delete(f"/api/catalogue/{key}")
            self.assertEqual(response.json(), {"ok": True, "id": "a"})
            self.assertIn("no-store", response.headers["cache-control"])
        self.assertEqual(self.client.get("/api/account").json()["favorites"], [])
        self.assertEqual(self.client.put("/api/account/favorites/old").status_code, 404)
        reopened = accounts.Accounts(self.store.path)
        self.assertEqual(admin.hidden(reopened, "full"), {"a"})
        self.assertEqual(admin.hidden(reopened, "validation"), set())
        self.assertEqual(self.visibility.hidden, {"a"})
        with self.store.connection() as db:
            row = db.execute("SELECT actor, hidden_at FROM catalogue_hidden").fetchone()
            self.assertEqual(row["actor"], self.uid)
            self.assertGreater(row["hidden_at"], 0)
            db.execute("UPDATE catalogue_hidden SET meme='old'")
        for key in ("a", "old"):
            response = self.client.put(f"/api/catalogue/{key}")
            self.assertEqual(response.json(), {"ok": True, "id": "a"})
        self.assertEqual(admin.hidden(self.store, "full"), set())
        self.assertEqual(self.client.get("/api/account").json()["favorites"], ["a"])

    def test_concurrent_visibility_agrees_with_committed_exclusions(self):
        self.register()
        admin.set_role(self.store, True, uid=self.uid)
        with ThreadPoolExecutor(max_workers=4) as threads:
            results = list(
                threads.map(
                    self.client.delete,
                    ["/api/catalogue/" + key for key in ("a", "b", "a", "old")],
                )
            )
        self.assertTrue(all(r.status_code == 200 for r in results))
        self.assertEqual(admin.hidden(self.store, "full"), {"a", "b"})
        self.assertEqual(self.visibility.hidden, {"a", "b"})
