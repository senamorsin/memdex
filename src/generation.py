"""Single-process FIFO with account-bound generation credits and private results."""

import io
import json
import logging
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

from src import accounts, generation_references, meme_ideas
from src.flux_bridge import (
    MODERATION_ERROR,
    STYLES,
    CapacityTimeout,
    Rendered,
    validate_prompt,
)
from src.generation_translation import DraftTranslations

GRANTS = {3: 1, 5: 3, 7: 5, 8: 8, 10: 9, 11: 10}
TTL = 24 * 3600
MAX_TEXT_BYTES = 12 * 1024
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
        self.drafting = set()
        self.draft_lock = threading.Lock()
        self.translations = DraftTranslations()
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
                    style TEXT,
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
            if "style" not in columns:
                # Only the resolved style identifier. Free text stays in memory.
                db.execute("ALTER TABLE generations ADD COLUMN style TEXT")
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
            import fcntl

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
            self.translations.expire(all_drafts=True)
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
        self.translations.expire()
        # Keep the small receipt for each completed generation permanently.
        with self.accounts.connection() as db:
            db.execute(
                """UPDATE generations SET png=NULL, background=NULL, source_id=NULL
                   WHERE png IS NOT NULL AND finished_at<=?""",
                (int(time.time()) - TTL,),
            )

    def _balance(self, uid, *, check_renderer=True):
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
            "available": self.available if check_renderer else False,
            "job": None,
            "results": [],
        }

    def _credits(self, db, uid, balance):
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

    def _status(self, db, uid, balance):
        self._credits(db, uid, balance)
        latest = db.execute(
            """SELECT seq, id, source_id, style, state, error FROM generations
               WHERE user_id=? ORDER BY seq DESC LIMIT 1""",
            (uid,),
        ).fetchone()
        balance["results"] = [
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "style": r["style"],
                "created_at": r["finished_at"],
            }
            for r in db.execute(
                """SELECT id, source_id, style, finished_at FROM generations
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
                "style": latest["style"],
                "error": latest["error"],
                "ahead": ahead,
                "waiting": latest["state"] == "running"
                and getattr(self.renderer, "waiting", False) is True,
            }
        return balance

    def status(self, uid):
        balance = self._balance(uid)
        if uid is None:
            return balance
        with self.accounts.connection() as db:
            db.execute("BEGIN")
            return self._status(db, uid, balance)

    def _can_translate(self, topic, prompt, caption):
        enabled = getattr(self.renderer, "translate", False) is True
        return enabled and not generation_references.mentions_sokolov(
            topic, prompt, caption
        )

    def idea(self, uid, topic, previous=None):
        # Drafts need an unused credit, but no GPU health probe or image history.
        balance = self._balance(uid, check_renderer=False)
        with self.accounts.connection() as db:
            self._credits(db, uid, balance)
        if not balance["unlimited"] and not balance["remaining"]:
            raise accounts._error(403, "Нет доступных генераций.")
        with self.draft_lock:
            if uid in self.drafting or len(self.drafting) >= 2:
                raise accounts._error(
                    429, "Помощник занят. Попробуйте через несколько секунд."
                )
            self.drafting.add(uid)
        try:
            validate_prompt(topic, "")
            draft = meme_ideas.draft(topic, previous=previous)
            validate_prompt(draft["prompt"], draft["caption"])
            if self._can_translate(topic, draft["prompt"], draft["caption"]):
                with self.draft_lock:
                    if len(self.drafting) == 1 and not self.closed.is_set():
                        self.translations.prepare(uid, draft["prompt"])
            return draft
        except ValueError:
            raise accounts._error(422, MODERATION_ERROR) from None
        except RuntimeError:
            raise accounts._error(
                503,
                "Не удалось придумать мем. Попробуйте ещё раз или опишите сцену сами.",
            ) from None
        finally:
            with self.draft_lock:
                self.drafting.remove(uid)

    def submit(self, uid, prompt, caption, style, source_id, request_id, **options):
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
                previous = status["job"]
                if previous and previous["state"] == "failed":
                    # Preserve keyed receipts across subsequent submissions. A
                    # delayed retry must never reserve another generation.
                    db.execute(
                        "DELETE FROM generations WHERE id=? AND request_id IS NULL",
                        (previous["id"],),
                    )
                    db.execute(
                        "UPDATE generations SET source_id=NULL, style=NULL, error=NULL WHERE id=?",
                        (previous["id"],),
                    )
                key = secrets.token_urlsafe(24)
                if style == "random":
                    style = secrets.choice(tuple(STYLES))
                db.execute(
                    """INSERT INTO generations(id, user_id, request_id, source_id, style, state, charged)
                       VALUES (?, ?, ?, ?, ?, 'queued', ?)""",
                    (key, uid, request_id, source_id, style, not status["unlimited"]),
                )
                status = self._status(db, uid, balance)
                supported = not options.get("reference") and self._can_translate(
                    options.get("topic", ""), prompt, caption
                )
                with self.draft_lock:
                    prepared = self.translations.take(
                        uid,
                        prompt,
                        queued=bool(ahead and supported and not self.drafting),
                    )
                if prepared is not None and supported:
                    options["prepared"] = prepared
                # The worker must claim the row with a write, so it cannot
                # begin rendering until this transaction commits.
                self.tasks.put((key, prompt, caption, style, options))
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

    def _run(self, key, prompt, caption, style, options):
        try:
            with self.accounts.connection() as db:
                claimed = db.execute(
                    "UPDATE generations SET state='running' WHERE id=? AND state='queued'",
                    (key,),
                ).rowcount
            if not claimed:
                return
            rendered = self.renderer(prompt, caption, style, **options)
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
            logging.getLogger(__name__).warning(
                "Render failed (%s, HTTP %s)",
                type(exc).__name__,
                getattr(getattr(exc, "response", None), "status_code", "-"),
            )
            error = (
                MODERATION_ERROR
                if isinstance(exc, ValueError) and str(exc) == MODERATION_ERROR
                else FAILED
            )
            if isinstance(exc, CapacityTimeout):
                error = "Не дождались свободной видеокарты. Попытка сохранена. Повторите позже."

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
    body = await accounts._body(
        request, generation_references.MAX_BASE64 + MAX_TEXT_BYTES
    )
    text_fields = {k: v for k, v in body.items() if k != "reference"}
    if len(json.dumps(text_fields)) > MAX_TEXT_BYTES:
        raise accounts._error(413, "Слишком большой запрос.")
    return body


async def _idea_payload(request: Request):
    # A previous scene and caption can contain up to 600 JSON-escaped characters.
    return await accounts._body(request, MAX_TEXT_BYTES)


@router.post("/idea")
def idea(
    request: Request,
    uid: Annotated[int, Depends(accounts.require_user)],
    body: Annotated[dict, Depends(_idea_payload)],
):
    topic = body.get("topic")
    if (
        not isinstance(topic, str)
        or not topic.strip()
        or len(topic) > 80
        or not topic.isprintable()
    ):
        raise accounts._error(422, "Введите тему длиной до 80 символов.")
    return request.app.state.generation.idea(uid, topic.strip(), body.get("previous"))


@router.post("", status_code=202)
def create(
    request: Request,
    uid: Annotated[int, Depends(accounts.require_user)],
    body: Annotated[dict, Depends(_payload)],
):
    prompt = body.get("prompt")
    caption = body.get("caption", "")
    style = body.get("style", "custom")
    custom_style = body.get("custom_style", "")
    topic = body.get("topic", "")
    pose_from_reference = body.get("pose_from_reference", False)
    source_id = body.get("source_id")
    if not isinstance(prompt, str) or len(prompt) > 400 or len(prompt.strip()) < 3:
        raise accounts._error(422, "Описание должно содержать от 3 до 400 символов.")
    if not isinstance(caption, str) or len(caption) > 200:
        raise accounts._error(422, "Подпись должна содержать не более 200 символов.")
    if not isinstance(style, str) or (
        style not in STYLES and style not in ("custom", "random")
    ):
        raise accounts._error(422, "Выберите стиль изображения.")
    if (
        not isinstance(custom_style, str)
        or len(custom_style) > 100
        or (custom_style and style != "custom")
    ):
        raise accounts._error(422, "Опишите свой стиль в пределах 100 символов.")
    if not isinstance(topic, str) or len(topic) > 80:
        raise accounts._error(422, "Слишком длинная тема.")
    try:
        pose = generation_references.validate_pose(
            body.get("pose", ""),
            pose_from_reference,
            sokolov=generation_references.mentions_sokolov(prompt, caption, topic),
            uploaded=bool(body.get("reference")),
        )
    except ValueError as exc:
        raise accounts._error(422, str(exc)) from None
    options = {}
    if pose:
        options["pose"] = pose
    if pose_from_reference:
        options["pose_from_reference"] = True
    if custom_style.strip():
        options["custom_style"] = custom_style.strip()
    if topic.strip():
        options["topic"] = topic.strip()
    if "lowres_strength" in body:
        strength = body["lowres_strength"]
        if style != "lowres" or type(strength) is not int or not 1 <= strength <= 100:
            raise accounts._error(422, "Степень сжатия должна быть от 1 до 100.")
        options["lowres_strength"] = strength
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
        for c in prompt + caption.replace("\n", "") + custom_style + topic
    ):
        raise accounts._error(422, "Уберите управляющие символы.")
    prompt = prompt.strip()
    try:
        validate_prompt(prompt, caption)
        if custom_style or topic:
            validate_prompt(custom_style, topic)
        if pose:
            validate_prompt(pose, "")
    except ValueError:
        raise accounts._error(422, MODERATION_ERROR) from None
    if "reference" in body:
        try:
            options["reference"] = generation_references.decode_upload(
                body["reference"]
            )
        except ValueError:
            raise accounts._error(
                422, "Выберите изображение JPEG, PNG или WebP до 1024 пикселей и 1 МБ."
            ) from None
    return request.app.state.generation.submit(
        uid, prompt, caption, style, source_id, request_id, **options
    )


@router.get("/{id}/result")
def result(id: str, request: Request, background: bool = False):
    return request.app.state.generation.result(
        accounts.current_user(request), id, background
    )
