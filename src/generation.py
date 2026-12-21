"""Single-process FIFO with account-bound generation credits and private results."""

import fcntl
import io
import os
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
from queue import Empty, SimpleQueue
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from PIL import Image

from src import accounts
from src.flux_bridge import MODERATION_ERROR, STYLES, Rendered, validate_prompt

GRANTS = {3: 1, 5: 3, 7: 5, 8: 8, 10: 9, 11: 10}
TTL = 24 * 3600
FAILED = "Не удалось создать мем. Попытка сохранена."
INTERRUPTED = "Генерация прервалась. Попытка сохранена."
PENDING = "state IN ('queued', 'running')"


def _validate_png(data):
    if not isinstance(data, bytes) or len(data) > 4 << 20:
        raise ValueError
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        image.verify()


class Generation:
    def __init__(self, accounts, achievements, renderer, *, capacity=32, workers=1):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Invalid generation capacity")
        if type(workers) is not int or workers < 1:
            raise ValueError("Invalid generation worker count")
        self.accounts = accounts
        self.achievements = achievements
        self.renderer = renderer
        self.capacity = capacity
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.tasks = SimpleQueue()
        self.threads = []
        with accounts.connection() as db:
            db.executescript(f"""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS generation_unlimited (
                    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS generations (
                    seq INTEGER PRIMARY KEY,
                    id TEXT NOT NULL UNIQUE,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    request_id TEXT,
                    source_id TEXT,
                    state TEXT NOT NULL CHECK(state IN ('queued', 'running', 'done', 'failed')),
                    finished_at INTEGER,
                    error TEXT,
                    charged INTEGER NOT NULL DEFAULT 1,
                    png BLOB,
                    background BLOB,
                    UNIQUE(user_id, request_id)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS generation_pending
                    ON generations(user_id) WHERE {PENDING};
                CREATE INDEX IF NOT EXISTS generation_history ON generations(user_id, seq);
                CREATE INDEX IF NOT EXISTS generation_expiry
                    ON generations(finished_at) WHERE png IS NOT NULL;
            """)
            columns = {
                row["name"] for row in db.execute("PRAGMA table_info(generations)")
            }
            if "background" not in columns:
                db.execute("ALTER TABLE generations ADD COLUMN background BLOB")
            if "charged" not in columns:
                # All jobs submitted before the migration used earned credits.
                db.execute(
                    "ALTER TABLE generations ADD COLUMN charged INTEGER NOT NULL DEFAULT 1"
                )
        # A second web server may read the same account DB. Only the queue
        # owner can invalidate reservations or dispatch work to the GPU.
        fd = os.open(
            f"{accounts.path}.generation.lock",
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
            0o600,
        )
        self.guard = os.fdopen(fd, "rb")
        try:
            fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.guard.close()
            self.renderer = None
            return
        # Only in-memory tasks contain prompts. A restart releases their holds.
        self._interrupt()
        self._expire()
        if renderer is None:
            self.guard.close()
        self.threads = [
            threading.Thread(target=self._work, daemon=True) for _ in range(workers)
        ]
        for thread in self.threads:
            thread.start()

    def _interrupt(self):
        with self.accounts.connection() as db:
            db.execute(
                f"UPDATE generations SET state='failed', error=? WHERE {PENDING}",
                (INTERRUPTED,),
            )

    def close(self):
        with self.lock:
            if self.closed.is_set():
                return
            self.closed.set()
            for _ in self.threads:
                self.tasks.put(None)
            if not self.guard.closed:
                with self.guard:
                    self._interrupt()
        deadline = time.monotonic() + 1
        for thread in self.threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))

    @property
    def available(self):
        return (
            not self.closed.is_set()
            and self.renderer is not None
            and bool(getattr(self.renderer, "available", True))
        )

    def _expire(self):
        # Keep the small receipt for each completed generation permanently.
        with self.accounts.connection() as db:
            db.execute(
                """UPDATE generations SET png=NULL, background=NULL, source_id=NULL
                   WHERE png IS NOT NULL AND finished_at<=?""",
                (int(time.time()) - TTL,),
            )

    def _balance(self, uid):
        earned = (
            sum(card["earned"] for card in self.achievements.list(uid)) if uid else 0
        )
        total = max((grant for n, grant in GRANTS.items() if n <= earned), default=0)
        return {
            "earned": earned,
            "unlimited": False,
            "total": total,
            "remaining": total,
            "next": next((n for n in GRANTS if n > earned), None),
            "available": self.available,
            "job": None,
            "results": [],
        }

    @staticmethod
    def _status(db, uid, balance):
        unlimited = db.execute(
            "SELECT 1 FROM generation_unlimited WHERE user_id=?", (uid,)
        ).fetchone()
        if unlimited:
            balance.update(unlimited=True, total=None, remaining=None, next=None)
        else:
            # A pending job reserves a credit until failure. Unlimited jobs stay
            # free even if the account later returns to its earned balance.
            used = db.execute(
                """SELECT count(*) FROM generations
                   WHERE user_id=? AND charged=1 AND state!='failed'""",
                (uid,),
            ).fetchone()[0]
            balance["remaining"] = max(0, balance["total"] - used)
        latest = db.execute(
            """SELECT seq, id, source_id, state, error FROM generations
               WHERE user_id=? ORDER BY seq DESC LIMIT 1""",
            (uid,),
        ).fetchone()
        balance["results"] = [
            {"id": r["id"], "source_id": r["source_id"], "created_at": r["finished_at"]}
            for r in db.execute(
                """SELECT id, source_id, finished_at FROM generations
                   WHERE user_id=? AND finished_at>? AND png IS NOT NULL ORDER BY seq DESC""",
                (uid, int(time.time()) - TTL),
            )
        ]
        if latest and (latest["state"] != "done" or balance["results"]):
            ahead = 0
            if latest["state"] == "queued":
                ahead = db.execute(
                    f"SELECT count(*) FROM generations WHERE {PENDING} AND seq<?",
                    (latest["seq"],),
                ).fetchone()[0]
            balance["job"] = {
                "id": latest["id"],
                "state": latest["state"],
                "source_id": latest["source_id"],
                "error": latest["error"],
                "ahead": ahead,
            }
        return balance

    def status(self, uid):
        balance = self._balance(uid)
        if uid is None:
            return balance
        with self.accounts.connection() as db:
            db.execute("BEGIN")
            return self._status(db, uid, balance)

    def submit(self, uid, prompt, caption, style, source_id, request_id):
        balance = self._balance(uid)
        # Serialize the commit and FIFO insertion together. Polling, downloads
        # and inference never need this lock.
        with self.lock:
            with self.accounts.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                status = self._status(db, uid, balance)
                if (
                    request_id
                    and db.execute(
                        "SELECT 1 FROM generations WHERE user_id=? AND request_id=?",
                        (uid, request_id),
                    ).fetchone()
                ):
                    return status
                if self.closed.is_set() or not status["available"]:
                    raise accounts._error(503, "Генератор временно недоступен.")
                if status["job"] and status["job"]["state"] in ("queued", "running"):
                    raise accounts._error(409, "Дождитесь окончания генерации.")
                if not status["unlimited"] and not status["remaining"]:
                    raise accounts._error(403, "Нет доступных генераций.")
                ahead = db.execute(
                    f"SELECT count(*) FROM generations WHERE {PENDING}"
                ).fetchone()[0]
                if ahead >= self.capacity:
                    raise HTTPException(
                        429,
                        "Очередь заполнена. Попробуйте позже.",
                        headers={**accounts.PRIVATE, "Retry-After": "30"},
                    )
                db.execute(
                    "DELETE FROM generations WHERE user_id=? AND state='failed'", (uid,)
                )
                key = secrets.token_urlsafe(24)
                db.execute(
                    """INSERT INTO generations(id, user_id, request_id, source_id, state, charged)
                       VALUES (?, ?, ?, ?, 'queued', ?)""",
                    (key, uid, request_id, source_id, not status["unlimited"]),
                )
                status = self._status(db, uid, balance)
                # The worker must claim the row with a write, so it cannot
                # begin inference until this transaction commits.
                self.tasks.put((key, prompt, caption, style))
            return status

    def result(self, uid, key, background=False):
        if uid is not None:
            with self.accounts.connection() as db:
                row = db.execute(
                    """SELECT CASE WHEN ? THEN coalesce(background, png) ELSE png END AS image
                       FROM generations WHERE user_id=? AND id=?
                       AND state='done' AND finished_at>? AND png IS NOT NULL""",
                    (background, uid, key, int(time.time()) - TTL),
                ).fetchone()
                if row:
                    return Response(
                        row["image"], media_type="image/png", headers=accounts.PRIVATE
                    )
        raise accounts._error(404, "Результат не найден или срок хранения истёк.")

    def _run(self, key, prompt, caption, style):
        try:
            with self.accounts.connection() as db:
                claimed = db.execute(
                    "UPDATE generations SET state='running' WHERE id=? AND state='queued'",
                    (key,),
                ).rowcount
            if not claimed:
                return
            rendered = self.renderer(prompt, caption, style)
            if isinstance(rendered, bytes):
                rendered = Rendered(rendered, None)
            _validate_png(rendered.png)
            if rendered.background is not None:
                _validate_png(rendered.background)
            with self.accounts.connection() as db:
                db.execute(
                    """UPDATE generations SET state='done', finished_at=?, png=?, background=?
                       WHERE id=? AND state='running'""",
                    (int(time.time()), rendered.png, rendered.background, key),
                )
            return
        except Exception as exc:  # noqa: BLE001 - any failed render releases its credit
            # Renderer errors can include the prompt or local server details.
            error = (
                MODERATION_ERROR
                if isinstance(exc, ValueError) and str(exc) == MODERATION_ERROR
                else FAILED
            )

        while not self.closed.is_set():
            try:
                with self.accounts.connection() as db:
                    db.execute(
                        f"UPDATE generations SET state='failed', error=? WHERE id=? AND {PENDING}",
                        (error, key),
                    )
                return
            except sqlite3.Error:
                self.closed.wait(1)

    def _work(self):
        cleanup_at = time.monotonic() + 60
        while True:
            if time.monotonic() >= cleanup_at:
                try:
                    self._expire()
                except sqlite3.Error:
                    pass  # Reads independently enforce the retention deadline.
                cleanup_at = time.monotonic() + 60
            try:
                task = self.tasks.get(timeout=60)
            except Empty:
                continue
            if task is None:
                return
            if not self.closed.is_set():
                self._run(*task)
            del task


router = APIRouter(prefix="/api/generation", dependencies=[Depends(accounts._private)])


@router.get("")
def status(request: Request):
    uid = accounts.current_user(request)
    if "x-memdex-user" in request.headers:
        accounts._check_tab(request, uid)
    return request.app.state.generation.status(uid)


async def _payload(request: Request):
    # Bound input and keep the raw description out of validation responses.
    return await accounts._body(request, 12 * 1024)


@router.post("", status_code=202)
def create(
    request: Request,
    uid: Annotated[int, Depends(accounts.require_user)],
    body: Annotated[dict, Depends(_payload)],
):
    prompt = body.get("prompt")
    caption = body.get("caption", "")
    style = body.get("style")
    source_id = body.get("source_id")
    if not isinstance(prompt, str) or len(prompt) > 400 or len(prompt.strip()) < 3:
        raise accounts._error(422, "Описание должно содержать от 3 до 400 символов.")
    if not isinstance(caption, str) or len(caption) > 200:
        raise accounts._error(422, "Подпись должна содержать не более 200 символов.")
    if not isinstance(style, str) or style not in STYLES:
        raise accounts._error(422, "Выберите стиль изображения.")
    if source_id is not None:
        if not isinstance(source_id, str) or not 1 <= len(source_id) <= 128:
            raise accounts._error(422, "Некорректный идентификатор мема.")
        if source_id not in request.app.state.search.catalogue.items:
            raise accounts._error(404, "Мем не найден.")
    request_id = request.headers.get("idempotency-key")
    if request_id is not None:
        if not re.fullmatch(
            r"[a-f\d]{16,64}|[a-f\d]{8}(?:-[a-f\d]{4}){3}-[a-f\d]{12}",
            request_id,
            re.IGNORECASE,
        ):
            raise accounts._error(422, "Некорректный идентификатор запроса.")
        request_id = request_id.lower().replace("-", "")
    caption = caption.replace("\r\n", "\n")
    if any(
        unicodedata.category(c) in ("Cc", "Cs")
        for c in prompt + caption.replace("\n", "")
    ):
        raise accounts._error(422, "Уберите управляющие символы.")
    prompt = prompt.strip()
    try:
        validate_prompt(prompt, caption)
    except ValueError:
        raise accounts._error(422, MODERATION_ERROR) from None
    return request.app.state.generation.submit(
        uid, prompt, caption, style, source_id, request_id
    )


@router.get("/{id}/result")
def result(id: str, request: Request, background: bool = False):
    return request.app.state.generation.result(
        accounts.current_user(request), id, background
    )
