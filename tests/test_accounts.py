"""Account API with a small public catalogue and no model startup."""

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.accounts import COOKIE, Accounts, router

API = "/api/account"
GUEST = {"user": None, "favorites": [], "achievements": []}
PASSWORD = "  Пароль с пробелами  "


class AccountTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "private/accounts.sqlite3"
        self.app = FastAPI()
        self.app.include_router(router)
        self.state = self.app.state
        self.state.accounts = Accounts(self.path)
        self.state.search = SimpleNamespace(
            catalogue=SimpleNamespace(
                items={"x": None, "y": None, "z": None}, aliases={"old": "y"}
            ),
            meta={"scope": "full"},
        )
        self.client = self.client_for()

    def client_for(self, base_url="http://testserver"):
        client = self.enterContext(TestClient(self.app, base_url=base_url))
        client.headers.update({"X-Memdex": "1", "Origin": base_url})
        return client

    def sign_in(self, name="Ёжик", action="register", client=None):
        client = client or self.client
        r = client.post(
            API + "/" + action, json={"username": name, "password": PASSWORD}
        )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["cache-control"], "private, no-store")
        self.assertNotIn(PASSWORD, r.text)
        client.headers["X-Memdex-User"] = str(r.json()["user"]["id"])
        return r

    def test_guest_no_database_and_missing_or_invalid_write_headers(self):
        with patch.object(
            self.state.accounts, "connection", side_effect=AssertionError
        ):
            self.assertEqual(self.client.get(API).json(), GUEST)
            self.assertEqual(self.client.put(API + "/favorites/x").status_code, 401)
        for headers in (
            {"X-Memdex": "0"},
            {"Origin": "https://testserver"},
            {"Origin": "http://testserver:8000"},
            {"Origin": "null"},
        ):
            for path in ("/register", "/login", "/logout", "/import"):
                r = self.client.post(API + path, headers=headers)
                self.assertEqual(r.status_code, 403)
                self.assertIn("no-store", r.headers["cache-control"])

    def test_login_casefold_unicode_password_and_session_revocation(self):
        r = self.sign_in()
        cookie = r.headers["set-cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=lax", cookie)
        self.assertNotIn("Secure", cookie)
        old = self.client.cookies[COOKIE]
        self.assertEqual(self.client.post(API + "/logout").json(), GUEST)
        self.assertNotIn(COOKIE, self.client.cookies)
        del self.client.headers["X-Memdex-User"]
        self.assertEqual(
            self.client.get(API, headers={"Cookie": f"{COOKIE}={old}"}).json(), GUEST
        )
        duplicate = self.client.post(
            API + "/register", json={"username": "ёЖИК", "password": PASSWORD}
        )
        self.assertEqual(duplicate.status_code, 409)
        invalid = []
        for name in ("Ёжик", "никто"):
            error = self.client.post(
                API + "/login", json={"username": name, "password": PASSWORD.strip()}
            )
            self.assertEqual(error.status_code, 401)
            invalid.append(error.json())
        self.assertEqual(invalid[0], invalid[1])
        self.assertEqual(self.sign_in("ёЖиК", "login").json(), r.json())
        self.assertNotEqual(self.client.cookies[COOKIE], old)
        with self.state.accounts.connection() as db:
            db.execute("UPDATE sessions SET expires_at = 0")
        self.assertEqual(self.client.get(API).json(), GUEST)
        self.assertEqual(self.client.put(API + "/favorites/x").status_code, 401)

    def test_salted_hashes_private_store_and_opaque_tokens(self):
        secure = self.client_for("https://testserver")
        self.assertIn("Secure", self.sign_in(client=secure).headers["set-cookie"])
        self.sign_in("Другой")
        if os.name == "nt":
            # Windows stat reports 0666 even for private files. Inspect the ACL.
            import subprocess
            for path in (self.path, self.path.parent):
                result = subprocess.check_output([
                    "pwsh.exe", "-NoProfile", "-Command",
                    "$acl=Get-Acl -LiteralPath $env:MEMDEX_TEST_PATH; "
                    "$acl.GetAccessRules($true,$true,[System.Security.Principal.SecurityIdentifier]) | "
                    "Where-Object AccessControlType -eq Allow | ForEach-Object {$_.IdentityReference.Value}",
                ], env={**os.environ, "MEMDEX_TEST_PATH": str(path)}, text=True)
                self.assertTrue(result.strip())
                self.assertFalse(set(result.splitlines()) & {"S-1-1-0", "S-1-5-11", "S-1-5-32-545"})
        else:
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
        with self.state.accounts.connection() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            rows = db.execute("SELECT salt, password_hash FROM users").fetchall()
            self.assertNotEqual(rows[0]["salt"], rows[1]["salt"])
            self.assertNotEqual(rows[0]["password_hash"], rows[1]["password_hash"])
        raw = self.path.read_bytes()
        self.assertNotIn(PASSWORD.encode(), raw)
        self.assertNotIn(secure.cookies[COOKIE].encode(), raw)
        self.assertNotIn(self.client.cookies[COOKIE].encode(), raw)

    def test_replacing_session_preserves_other_device(self):
        first = self.sign_in().json()
        token = self.client.cookies[COOKIE]
        device = self.client_for()
        self.assertEqual(self.sign_in(action="login", client=device).json(), first)
        second = self.sign_in("Другая").json()
        self.assertNotEqual(second["user"]["id"], first["user"]["id"])
        self.assertNotEqual(self.client.cookies[COOKIE], token)
        old = self.client.get(API, headers={"Cookie": f"{COOKIE}={token}"})
        self.assertEqual(old.json(), GUEST)
        self.assertEqual(device.get(API).json(), first)
        self.assertEqual(self.client.get(API).json(), second)

    def test_profiles_survive_restart_and_isolate_users_and_catalogues(self):
        owner = self.sign_in().json()["user"]
        self.state.achievements = SimpleNamespace(
            list=lambda uid: [{"id": "test"}] if uid == owner["id"] else []
        )
        for key in ("x", "old", "x"):
            self.client.put(API + "/favorites/" + key)
        self.assertEqual(self.client.put(API + "/favorites/missing").status_code, 404)
        other = self.client_for()
        second = self.sign_in("Другой", client=other).json()
        self.assertNotEqual(owner, second["user"])
        self.assertEqual(second, {**GUEST, "user": second["user"]})
        with patch.dict(os.environ, MEMDEX_ACCOUNTS_DB=str(self.path)):
            self.state.accounts = Accounts()
        profile = {
            "user": owner,
            "favorites": ["y", "x"],
            "achievements": [{"id": "test"}],
        }
        self.assertEqual(self.client.get(API).json(), profile)
        self.assertEqual(
            self.sign_in("ёЖИК", "login", self.client_for()).json(), profile
        )
        self.state.search.meta["scope"] = "validation"
        self.assertEqual(self.client.get(API).json()["favorites"], [])
        self.state.search.meta["scope"] = "full"
        del self.state.search.catalogue.items["x"]
        self.assertEqual(self.client.get(API).json()["favorites"], ["y"])
        self.assertEqual(
            self.client.delete(API + "/favorites/old").json(), {"favorites": []}
        )

    def test_stale_tab_cannot_modify_current_profile_or_log_out(self):
        self.sign_in()
        for stale in (None, "999"):
            if stale:
                self.client.headers["X-Memdex-User"] = stale
            else:
                del self.client.headers["X-Memdex-User"]
            self.assertEqual(self.client.put(API + "/favorites/x").status_code, 409)
            self.assertEqual(
                self.client.post(API + "/import", json={"ids": ["x"]}).status_code, 409
            )
            self.assertEqual(self.client.post(API + "/logout").status_code, 409)
            profile = self.client.get(API).json()
            self.assertEqual(profile["user"]["username"], "Ёжик")
            self.assertEqual(profile["favorites"], [])

    def test_explicit_import_ignores_unknown_ids_and_keeps_order(self):
        self.sign_in()
        for _ in range(2):
            r = self.client.post(
                API + "/import", json={"ids": ["old", "x", "y", "unknown", "z"]}
            )
            self.assertEqual(r.json(), {"favorites": ["y", "x", "z"]})
        for invalid in ("x", ["x", 1], ["x"] * 5001):
            self.assertEqual(
                self.client.post(API + "/import", json={"ids": invalid}).status_code,
                422,
            )
        # A later index revision can merge existing saved ids.
        self.state.search.catalogue.aliases["x"] = "y"
        self.assertEqual(
            self.client.delete(API + "/favorites/y").json(), {"favorites": ["z"]}
        )

    def test_concurrent_additions_do_not_overwrite_each_other(self):
        self.sign_in()
        with ThreadPoolExecutor(max_workers=6) as pool:
            paths = [
                API + "/favorites/" + key for key in ("x", "y", "z", "old", "x", "z")
            ]
            for r in pool.map(self.client.put, paths):
                self.assertEqual(r.status_code, 200)
        self.assertCountEqual(self.client.get(API).json()["favorites"], ["x", "y", "z"])

    def test_input_limits_no_password_echo_and_throttling(self):
        for name, password in (
            ("x", PASSWORD),
            ("<tag>", PASSWORD),
            ("x" * 33, PASSWORD),
            ("имя", "short"),
            ("имя", "x" * 129),
            ("имя", [PASSWORD]),
        ):
            r = self.client.post(
                API + "/register", json={"username": name, "password": password}
            )
            self.assertEqual(r.status_code, 422)
            self.assertNotIn(PASSWORD, r.text)
        self.assertEqual(
            self.client.post(API + "/login", content=b"a" * 4097).status_code, 413
        )
        for index in range(9):
            r = self.client.post(
                API + "/login", headers={"X-Forwarded-For": f"192.0.2.{index}"}, json={}
            )
        self.assertEqual(r.status_code, 429)
        self.assertEqual(r.headers["retry-after"], "60")
