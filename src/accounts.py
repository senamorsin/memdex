"""Local accounts, revocable sessions and per-catalogue saved memes."""

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
from collections import deque
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response

DEFAULT_DB = Path("data/private/accounts.sqlite3")
COOKIE = "memdex_session"
SESSION_SECONDS = 30 * 24 * 3600
PRIVATE = {"Cache-Control": "private, no-store"}


def _error(status, message):
    return HTTPException(status, message, headers=PRIVATE)


class Accounts:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("MEMDEX_ACCOUNTS_DB") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.path.is_symlink():
            raise OSError("Account database cannot be a symbolic link")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            if os.name != "nt":
                os.fchmod(fd, 0o600)
        finally:
            os.close(fd)

        # Bound scrypt's working memory without occupying the search thread pool.
        self.auth_slots = anyio.CapacityLimiter(4)
        self._attempts = deque()
        self._lock = threading.Lock()
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    username TEXT NOT NULL,
                    username_key TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash BLOB PRIMARY KEY NOT NULL,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
                CREATE TABLE IF NOT EXISTS favorites (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    scope TEXT NOT NULL,
                    meme TEXT NOT NULL,
                    saved_at INTEGER,
                    UNIQUE(user_id, scope, meme)
                );
                CREATE TABLE IF NOT EXISTS catalogue_moderators (
                    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                    granted_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS catalogue_hidden (
                    scope TEXT NOT NULL,
                    meme TEXT NOT NULL,
                    hidden_at INTEGER NOT NULL,
                    actor INTEGER REFERENCES users(id) ON DELETE SET NULL,
                    PRIMARY KEY(scope, meme)
                );
            """)
            # Serialize migrations when two local processes share this file.
            # Unknown save times stay NULL, including imports from older browsers.
            db.execute("BEGIN IMMEDIATE")
            columns = {r["name"] for r in db.execute("PRAGMA table_info(favorites)")}
            if "saved_at" not in columns:
                db.execute("ALTER TABLE favorites ADD COLUMN saved_at INTEGER")

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db

    def limit_attempts(self, peer):
        # The LAN server connects directly to clients. Ignore forwarded headers.
        with self._lock:
            now = time.monotonic()
            attempts = self._attempts
            while attempts and attempts[0][0] <= now - 60:
                attempts.popleft()
            if len(attempts) >= 600 or sum(ip == peer for _, ip in attempts) >= 15:
                raise HTTPException(
                    429,
                    "Слишком много попыток. Попробуйте через минуту.",
                    headers={**PRIVATE, "Retry-After": "60"},
                )
            attempts.append((now, peer))


def _digest(token):
    return hashlib.sha256(token.encode("ascii")).digest()


def _session(request):
    token = request.cookies.get(COOKIE, "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", token):
        return None
    return _digest(token)


def _user(request):
    digest = _session(request)
    if digest is None:
        return None
    with request.app.state.accounts.connection() as db:
        row = db.execute(
            """SELECT users.id, username FROM sessions JOIN users ON users.id = user_id
               WHERE token_hash = ? AND expires_at > ?""",
            (digest, int(time.time())),
        ).fetchone()
    return dict(row) if row else None


def current_user(request: Request) -> int | None:
    user = _user(request)
    return user["id"] if user else None


def check_write(request: Request):
    origin = request.headers.get("origin")
    if request.headers.get("x-memdex") != "1" or (
        origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
    ):
        raise _error(403, "Обновите страницу и повторите действие.")


def _check_tab(request, user_id):
    # A cookie can be replaced by another tab while the old profile stays open.
    expected = str(user_id) if user_id is not None else None
    if request.headers.get("x-memdex-user") != expected:
        raise _error(409, "Аккаунт изменился в другой вкладке. Обновите страницу.")


def require_user(request: Request) -> int:
    check_write(request)
    user_id = current_user(request)
    if user_id is None:
        raise _error(401, "Войдите в аккаунт.")
    _check_tab(request, user_id)
    return user_id


async def _body(request, limit):
    # Keep credentials out of FastAPI's automatic validation error responses.
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise _error(413, "Слишком большой запрос.")
        data.extend(chunk)
    try:
        value = json.loads(data)
        if isinstance(value, dict):
            return value
    except (ValueError, RecursionError):
        pass
    raise _error(422, "Некорректный запрос.")


def _credentials(body):
    name, password = body.get("username"), body.get("password")
    name = unicodedata.normalize("NFKC", name.strip()) if isinstance(name, str) else ""
    if not re.fullmatch(r"[\w.-]{3,32}", name):
        raise _error(
            422,
            "Имя от 3 до 32 символов. Можно использовать буквы, цифры, точку, дефис и подчёркивание.",
        )
    if not isinstance(password, str) or not 8 <= len(password) <= 128:
        raise _error(422, "Пароль должен содержать от 8 до 128 символов.")
    try:
        return name, password.encode("utf-8")
    except UnicodeEncodeError:
        raise _error(422, "Недопустимый символ в пароле.") from None


def _password_hash(password, salt):
    return hashlib.scrypt(
        password, salt=salt, n=2**15, r=8, p=3, dklen=32, maxmem=64 * 1024**2
    )


def _authenticate(request, response, name, password, register):
    accounts = request.app.state.accounts
    _check_tab(request, current_user(request))
    key = name.casefold()
    with accounts.connection() as db:
        if register:
            salt = secrets.token_bytes(16)
            password_hash = _password_hash(password, salt)
            try:
                user_id = db.execute(
                    """INSERT INTO users(username, username_key, salt, password_hash)
                       VALUES (?, ?, ?, ?)""",
                    (name, key, salt, password_hash),
                ).lastrowid
            except sqlite3.IntegrityError:
                raise _error(409, "Это имя уже занято.") from None
        else:
            row = db.execute(
                "SELECT * FROM users WHERE username_key = ?", (key,)
            ).fetchone()
            # Run the same expensive check even for an unknown name.
            actual = _password_hash(
                password, row["salt"] if row else secrets.token_bytes(16)
            )
            if not row or not secrets.compare_digest(actual, row["password_hash"]):
                raise _error(401, "Неверное имя или пароль.")
            user_id, name = row["id"], row["username"]

        token = secrets.token_urlsafe(32)
        now = int(time.time())
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_session(request),))
        db.execute(
            "INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_digest(token), user_id, now + SESSION_SECONDS),
        )
    response.set_cookie(
        COOKIE,
        token,
        max_age=SESSION_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
    )
    return _profile(request, {"id": user_id, "username": name})


def favorite_history(request, user_id, *, add=(), remove=None, saved_at=None):
    engine = request.app.state.search
    catalogue = engine.catalogue
    aliases = getattr(catalogue, "aliases", {})
    scope = engine.meta.get("scope", "validation")
    with request.app.state.accounts.connection() as db:
        if add:
            db.executemany(
                """INSERT INTO favorites(user_id, scope, meme, saved_at) VALUES (?, ?, ?, ?)
                   ON CONFLICT(user_id, scope, meme) DO NOTHING""",
                ((user_id, scope, key, saved_at) for key in reversed(add)),
            )
        if remove is not None:
            # A previously saved id may now be an alias after a catalogue refresh.
            ids = [remove] + [k for k, v in aliases.items() if v == remove]
            db.executemany(
                "DELETE FROM favorites WHERE user_id = ? AND scope = ? AND meme = ?",
                ((user_id, scope, key) for key in ids),
            )
        rows = db.execute(
            """SELECT meme, saved_at FROM favorites WHERE user_id = ? AND scope = ?
               ORDER BY id DESC""",
            (user_id, scope),
        )
        history = {}
        for row in rows:
            key = aliases.get(row["meme"], row["meme"])
            if key in catalogue.items:
                history.setdefault(key, row["saved_at"])
        return history


def _favorites(request, user_id, **changes):
    return list(favorite_history(request, user_id, **changes))


def can_moderate(db, user_id):
    return (
        db.execute(
            "SELECT 1 FROM catalogue_moderators WHERE user_id = ?", (user_id,)
        ).fetchone()
        is not None
    )


def _profile(request, user):
    if not user:
        return {"user": None, "favorites": [], "achievements": []}
    achievements = getattr(request.app.state, "achievements", None)
    profile = {
        "user": user,
        "favorites": _favorites(request, user["id"]),
        "achievements": achievements.list(user["id"])
        if achievements is not None
        else [],
    }
    with request.app.state.accounts.connection() as db:
        if can_moderate(db, user["id"]):
            profile["can_moderate"] = True
    return profile


async def _private(response: Response):
    response.headers.update(PRIVATE)


router = APIRouter(prefix="/api/account", dependencies=[Depends(_private)])


@router.get("")
def account(request: Request):
    return _profile(request, _user(request))


async def _auth(request, response, *, register):
    check_write(request)
    accounts = request.app.state.accounts
    accounts.limit_attempts(request.client.host if request.client else None)
    username, password = _credentials(await _body(request, 4096))
    return await anyio.to_thread.run_sync(
        _authenticate,
        request,
        response,
        username,
        password,
        register,
        limiter=accounts.auth_slots,
    )


@router.post("/register")
async def register(request: Request, response: Response):
    return await _auth(request, response, register=True)


@router.post("/login")
async def login(request: Request, response: Response):
    return await _auth(request, response, register=False)


@router.post("/logout")
def logout(request: Request, response: Response):
    require_user(request)
    with request.app.state.accounts.connection() as db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_session(request),))
    response.delete_cookie(
        COOKIE, httponly=True, secure=request.url.scheme == "https", samesite="lax"
    )
    return _profile(request, None)


@router.put("/favorites/{id}")
@router.delete("/favorites/{id}")
def favorite(request: Request, id: str):
    user_id = require_user(request)
    catalogue = request.app.state.search.catalogue
    key = getattr(catalogue, "aliases", {}).get(id, id)
    if key not in catalogue.items:
        raise _error(404, "Мем не найден.")
    change = (
        {"add": [key], "saved_at": int(time.time())}
        if request.method == "PUT"
        else {"remove": key}
    )
    return {"favorites": _favorites(request, user_id, **change)}


async def _import_ids(request: Request):
    check_write(request)
    ids = (await _body(request, 1024 * 1024)).get("ids")
    if (
        not isinstance(ids, list)
        or len(ids) > 5000
        or any(not isinstance(key, str) or not 1 <= len(key) <= 128 for key in ids)
    ):
        raise _error(
            422, "Неверный список избранного. За раз можно перенести до 5000 мемов."
        )
    return ids


@router.post("/import")
def import_favorites(request: Request, ids: Annotated[list[str], Depends(_import_ids)]):
    user_id = require_user(request)
    catalogue = request.app.state.search.catalogue
    aliases = getattr(catalogue, "aliases", {})
    keys = (aliases.get(key, key) for key in ids)
    add = list(dict.fromkeys(key for key in keys if key in catalogue.items))
    return {"favorites": _favorites(request, user_id, add=add)}
