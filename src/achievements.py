"""Per-account challenges. Only the server can report search and edit results."""

import hashlib
import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass

import regex
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from src.accounts import PRIVATE, require_user
from src.normalize import normalize, tokenize

MEMORY_SECONDS = 7
FORBIDDEN = {"кот", "кошка", "котёнок"}
CAPTION = {"первый", "курс", "поиск", "аудитория"}


@dataclass(frozen=True)
class Challenge:
    name: str
    description: str
    hint: str | None = None
    target: str | None = None
    goal: int = 1
    secret: bool = False
    limit: int = 12


CHALLENGES = {
    "agent": Challenge(
        "Агент Мемдекса",
        "Подпись скрыта. Опиши мем в поиске и открой его среди первых 12 результатов.",
        "Каким бытовым прибором стала утка?",
        target="d7deda55a5f4f131e4aa98371",
    ),
    "forbidden": Challenge(
        "Слово запрещено",
        "Найди и открой этот мем в первых 12 результатах. "
        "Не используй слова «кот», «кошка», «котёнок» и их формы.",
        "Выбери «По смыслу». Начни со слова «животное» и опиши, "
        "в каком куске оно спряталось и какая там начинка.",
        target="d71d8c409f4d34ee895eaec7d",
    ),
    "memory": Challenge(
        "Фотографическая память",
        "Запомни мем за 7 секунд. Когда он исчезнет, опиши его в поиске "
        "и открой среди первых 12 результатов.",
        "Вспомни, что у мыши на голове.",
        target="d0a0a331bb53eb46c9cd3183c",
    ),
    "rabbit": Challenge(
        "Вниз по кроличьей норе",
        "Нажми «Похожие» у пяти разных мемов подряд. Каждый следующий выбирай из предыдущей выдачи.",
        goal=5,
    ),
    "designer": Challenge(
        "Графический дизайнер",
        "Дважды измени текст на одном меме в редакторе. "
        "Сохрани результат в «Мои мемы» или скачай PNG.",
        goal=3,
    ),
    "precision": Challenge(
        "В двух словах",
        "Введи ровно два слова и открой этот мем среди первых трёх результатов.",
        "Выбери «По смыслу». Назови фамилию учёного и то, за что он благодарен.",
        target="da8968c62c51bb5ed0cb3ee7b",
        limit=3,
    ),
    "double": Challenge(
        "Двойное попадание",
        "Найди и открой этот мем дважды среди первых шести результатов. "
        "Сначала используй хотя бы два разных слова из подписи, "
        "затем опиши картинку без слов из подписи. Предлог «в» не считается.",
        "Выбери «По смыслу». Для первого запроса перепиши подпись целиком. "
        "Для второго опиши, у кого так много глаз.",
        target="ddd2da2d483798dbd4420e685",
        goal=2,
        limit=6,
    ),
    "secret1": Challenge(
        "Сигма",
        "Отправить в поиск один эмодзи 🗿.",
        "Иногда слова излишни",
        secret=True,
    ),
    "secret2": Challenge(
        "Рекурсия",
        "Скачать мем и найти его по картинке.",
        "Ты уже нашёл то, что ищешь",
        secret=True,
    ),
    "secret3": Challenge(
        "Защита прошла успешно",
        "Добавить в редакторе надпись «Вопросов нет».",
        "Эти слова мечтает услышать каждый студент",
        secret=True,
    ),
    "secret4": Challenge(
        "Палиндром",
        "Найти фразу, которая читается одинаково в обе стороны.",
        "Введи в поиск фразу из двух или более слов и хотя бы восьми букв. "
        "Прочти её справа налево. Ничего не изменилось? Пёс Азор знает такую.",
        secret=True,
    ),
}


def _card(key, challenge, row, now, available):
    progress = row["progress"] if row else 0
    earned = progress >= challenge.goal
    active = available and bool(row) and not earned
    hidden = challenge.secret and not earned
    seconds = 0
    if key == "memory" and active:
        seconds = max(0, math.ceil(row["activated_at"] + MEMORY_SECONDS - now))
    visible = active and challenge.target and (key != "memory" or seconds)
    hint = None
    if active and (hidden or json.loads(row["state"]).get("misses", 0) >= 3):
        hint = challenge.hint
    return {
        "key": key,
        "name": "???" if hidden else challenge.name,
        "description": "" if hidden else challenge.description,
        "secret": challenge.secret,
        "active": active,
        "earned": earned,
        "image": f"/image/{challenge.target}" if visible else None,
        "seconds_left": seconds,
        "hint": hint,
        "progress": progress,
        "goal": challenge.goal,
    }


@dataclass
class _Attempt:
    activated_at: float
    progress: int
    state: dict


class Achievements:
    def __init__(self, accounts, catalogue=None):
        self.accounts = accounts
        self.catalogue = catalogue
        with accounts.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS achievements (
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    key TEXT NOT NULL,
                    activated_at REAL NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    state TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (user_id, key)
                );
                CREATE TABLE IF NOT EXISTS achievement_downloads (
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    meme TEXT NOT NULL,
                    downloaded_at REAL NOT NULL,
                    PRIMARY KEY (user_id, meme)
                );
                CREATE TABLE IF NOT EXISTS achievement_edits (
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    job_hash BLOB NOT NULL,
                    depth INTEGER NOT NULL,
                    PRIMARY KEY (user_id, job_hash)
                );
            """)

    def _available(self, challenge):
        return (
            not challenge.target
            or self.catalogue is None
            or challenge.target in self.catalogue.items
        )

    def list(self, uid):
        with self.accounts.connection() as db:
            rows = {
                row["key"]: row
                for row in db.execute(
                    "SELECT * FROM achievements WHERE user_id = ?", (uid,)
                )
            }
        now = time.time()
        return [
            _card(key, challenge, rows.get(key), now, self._available(challenge))
            for key, challenge in CHALLENGES.items()
        ]

    def activate(self, uid, key):
        if key not in CHALLENGES:
            raise HTTPException(404, "Достижение не найдено.", headers=PRIVATE)
        if not self._available(CHALLENGES[key]):
            raise HTTPException(
                404,
                "Мем для этого задания недоступен в текущем каталоге.",
                headers=PRIVATE,
            )
        with self.accounts.connection() as db:
            # Replaying the timed picture preserves the hint and invalidates
            # any outstanding candidate from the previous viewing.
            db.execute(
                """INSERT INTO achievements(user_id, key, activated_at) VALUES (?, ?, ?)
                   ON CONFLICT(user_id, key) DO UPDATE SET
                       activated_at = excluded.activated_at,
                       state = json_remove(state, '$.candidate')
                   WHERE key = 'memory' AND progress = 0""",
                (uid, key, time.time()),
            )

    @contextmanager
    def _event(self, uid, started_at):
        # Serialize read/modify/write across tabs and editor workers. Only
        # active challenges that predate the action may receive credit.
        with self.accounts.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                """SELECT * FROM achievements
                   WHERE user_id = ? AND activated_at <= ?""",
                (uid, started_at),
            ).fetchall()
            active = {
                r["key"]: _Attempt(
                    r["activated_at"], r["progress"], json.loads(r["state"])
                )
                for r in rows
                if r["key"] in CHALLENGES
                and r["progress"] < CHALLENGES[r["key"]].goal
                and self._available(CHALLENGES[r["key"]])
            }
            yield db, active
            for row in rows:
                key = row["key"]
                attempt = active.get(key)
                if not attempt:
                    continue
                if attempt.progress >= CHALLENGES[key].goal:
                    attempt.state.clear()
                state = json.dumps(attempt.state)
                if attempt.progress != row["progress"] or state != row["state"]:
                    db.execute(
                        """UPDATE achievements SET progress = ?, state = ?
                           WHERE user_id = ? AND key = ?""",
                        (attempt.progress, state, uid, key),
                    )

    @staticmethod
    def _results(
        active, started_at, ids, *, typed=False, words=(), lemmas=(), source=None
    ):
        # Keep the latest submitted result set even if an older request
        # completes later. A different search mode breaks the previous chain.
        for key, attempt in active.items():
            challenge = CHALLENGES[key]
            if not challenge.target and key != "rabbit":
                continue
            state = attempt.state
            if started_at < state.get("latest", 0):
                continue
            state["latest"] = started_at
            if key == "rabbit":
                chain = state.get("chain", [])
                if source not in state.get("neighbors", []) or source in chain:
                    chain = []
                if source:
                    chain.append(source)
                state.update(chain=chain, neighbors=list(ids) if source else [])
                attempt.progress = len(chain)
                continue

            state["candidate"] = False
            if not typed:
                continue
            if key == "memory" and started_at < attempt.activated_at + MEMORY_SECONDS:
                continue
            candidate = challenge.target in ids[: challenge.limit]
            if candidate and key == "forbidden":
                candidate = FORBIDDEN.isdisjoint(lemmas)
            elif candidate and key == "precision":
                candidate = len(words) == 2 and all(w.isalpha() for w in words)
            elif candidate and key == "double":
                hits = len(CAPTION.intersection(lemmas))
                candidate = (
                    hits >= 2 if not attempt.progress else bool(words) and not hits
                )
            state["candidate"] = candidate
            if not candidate:
                state["misses"] = min(3, state.get("misses", 0) + 1)

    def search(self, uid, q, ids, started_at=None):
        started_at = time.time() if started_at is None else started_at
        query = normalize(q)
        # Morphological analysis can take time on a cold server. Don't
        # hold the database write lock while the dictionary is loading.
        words = regex.findall(r"[\p{L}\p{N}]+", query)
        lemmas = ()
        if any(
            c.target in ids[: c.limit]
            for c in (CHALLENGES["forbidden"], CHALLENGES["double"])
        ):
            lemmas = tokenize(query, "lemma")
        with self._event(uid, started_at) as (_, active):
            self._results(
                active, started_at, ids, typed=bool(query), words=words, lemmas=lemmas
            )
            if "secret1" in active and query in ("🗿", "🗿\ufe0f"):
                active["secret1"].progress = 1
            if "secret4" in active and len(words) >= 2:
                text = "".join(words)
                if len(text) >= 8 and text.isalpha() and text == text[::-1]:
                    active["secret4"].progress = 1

    def open(self, uid, meme_id):
        now = time.time()
        with self._event(uid, now) as (_, active):
            for key, attempt in active.items():
                if CHALLENGES[key].target == meme_id and attempt.state.get("candidate"):
                    attempt.progress += 1
                    # The next step requires a fresh query after this opening.
                    attempt.state.update(candidate=False, latest=now)

    def similar(self, uid, source_id, ids, started_at=None):
        started_at = time.time() if started_at is None else started_at
        with self._event(uid, started_at) as (_, active):
            self._results(active, started_at, ids, source=source_id)

    def download(self, uid, meme_id):
        now = time.time()
        with self._event(uid, now) as (db, active):
            if "secret2" in active:
                db.execute(
                    "INSERT OR IGNORE INTO achievement_downloads VALUES (?, ?, ?)",
                    (uid, meme_id, now),
                )

    def image_search(self, uid, ids, started_at=None):
        started_at = time.time() if started_at is None else started_at
        with self._event(uid, started_at) as (db, active):
            self._results(active, started_at, ids)
            if "secret2" not in active or not ids:
                return
            found = db.execute(
                """SELECT 1 FROM achievement_downloads
                   WHERE user_id = ? AND meme = ? AND downloaded_at <= ?""",
                (uid, ids[0], started_at),
            ).fetchone()
            if found:
                active["secret2"].progress = 1
                db.execute(
                    "DELETE FROM achievement_downloads WHERE user_id = ?", (uid,)
                )

    @staticmethod
    def _depth(db, uid, key):
        if not key:
            return 0
        row = db.execute(
            "SELECT depth FROM achievement_edits WHERE user_id = ? AND job_hash = ?",
            (uid, hashlib.sha256(key.encode()).digest()),
        ).fetchone()
        return row["depth"] if row else 0

    def edit(self, uid, job_key, parent_key, text, started_at):
        with self._event(uid, started_at) as (db, active):
            if "secret3" in active and regex.fullmatch(
                r"[\p{P} ]*вопросов[\p{P} ]+нет[\p{P} ]*", normalize(text)
            ):
                active["secret3"].progress = 1
            if "designer" in active:
                # The editor validates that a parent belongs to the same meme.
                # Keep only digests of job tokens, never the replacement text.
                depth = min(2, 1 + self._depth(db, uid, parent_key))
                db.execute(
                    "INSERT OR IGNORE INTO achievement_edits VALUES (?, ?, ?)",
                    (uid, hashlib.sha256(job_key.encode()).digest(), depth),
                )
                card = active["designer"]
                card.progress = max(card.progress, depth)

    def saved(self, uid, job_key):
        with self._event(uid, time.time()) as (db, active):
            if "designer" in active and self._depth(db, uid, job_key) >= 2:
                active["designer"].progress = CHALLENGES["designer"].goal
                db.execute("DELETE FROM achievement_edits WHERE user_id = ?", (uid,))


class Meme(BaseModel):
    id: str = Field(min_length=1, max_length=128)


def _visible(request: Request, meme: Meme):
    if meme.id not in request.app.state.search.catalogue.items:
        raise HTTPException(404, "Мем не найден.", headers=PRIVATE)
    return meme.id


router = APIRouter(prefix="/api/achievements")


@router.get("")
def achievements(
    request: Request, response: Response, uid: int = Depends(require_user)
):
    response.headers.update(PRIVATE)
    return {"achievements": request.app.state.achievements.list(uid)}


@router.post("/{key}/activate")
def activate(
    key: str, request: Request, response: Response, uid: int = Depends(require_user)
):
    request.app.state.achievements.activate(uid, key)
    return achievements(request, response, uid)


@router.post("/open")
def opened(
    request: Request,
    response: Response,
    uid: int = Depends(require_user),
    meme_id: str = Depends(_visible),
):
    request.app.state.achievements.open(uid, meme_id)
    return achievements(request, response, uid)


@router.post("/download")
def downloaded(
    request: Request,
    response: Response,
    uid: int = Depends(require_user),
    meme_id: str = Depends(_visible),
):
    request.app.state.achievements.download(uid, meme_id)
    return achievements(request, response, uid)
