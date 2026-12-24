"""Blind pairs and opt-in search events, isolated from account histories."""

import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from typing import Annotated, Literal

import anyio
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from src import accounts, personal_api
from src.personal_metrics import changes, coverage

router = APIRouter(
    prefix="/api/personal-study", dependencies=[Depends(accounts._private)]
)
Token = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Choice = Literal["left", "right", "tie", "skip"]
Duration = Annotated[float, Field(ge=0, le=86400000)]


class Input(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Vote(Input):
    pair: Token
    choice: Choice
    relevance: Choice | None = None
    diversity: Choice | None = None


class Exposure(Input):
    type: Literal["exposure"]
    exposure: Token
    session: Token
    variant: Literal["normal", "personal"]
    items: list[personal_api.MemeID] = Field(max_length=100)
    offset: int = Field(ge=0, le=100)
    elapsed: Duration
    ms: Duration
    fallback: bool
    cached: bool
    error: bool
    reformulation: bool


class Save(Input):
    type: Literal["save"]
    exposure: Token
    item: personal_api.MemeID


Event = TypeAdapter(Annotated[Exposure | Save, Field(discriminator="type")])


def _identity(request):
    accounts.check_write(request)
    token = request.headers.get("x-memdex-participant", "")
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        raise accounts._error(422, "Не удалось определить участника.")
    return token


async def _body(request, adapter):
    try:
        return adapter.validate_python(await accounts._body(request, 16384))
    except ValidationError:
        raise accounts._error(422, "Проверьте параметры исследования.") from None


def _digest(*values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def _result(row):
    if row["choice"] is None:
        return None
    return {
        "choice": row["choice"],
        "variant": row["side"],
        "metrics": json.loads(row["metrics"]),
    }


def _metrics(model, control, variant):
    def group(ids):
        scores = coverage(model, ids, set())
        return {
            "diversity": scores["diversity10"],
            "repeat": scores["repeat10"],
            "coverage": scores["template_coverage10"],
        }

    delta = changes(control, variant)
    return {
        "control": group(control),
        "variant": group(variant),
        "shift": delta["rank_shift20"],
        "overlap": delta["overlap10"],
    }


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if path.is_symlink():
            raise OSError("Study database cannot be a symbolic link")
        fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            if os.name != "nt":
                os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS pairs (
                  token TEXT PRIMARY KEY, participant TEXT, signature TEXT,
                  kind TEXT, settings TEXT, side TEXT, metrics TEXT, fallback INTEGER,
                  choice TEXT, relevance TEXT, diversity TEXT,
                  UNIQUE(participant,signature)
                );
                CREATE TABLE IF NOT EXISTS exposures (
                  participant TEXT, exposure TEXT, session TEXT, variant TEXT,
                  shown REAL, items TEXT, offset INTEGER, elapsed REAL, ms REAL,
                  fallback INTEGER, cached INTEGER, error INTEGER, reformulation INTEGER,
                  PRIMARY KEY(participant,exposure)
                );
                CREATE TABLE IF NOT EXISTS saves (
                  participant TEXT, exposure TEXT, position INTEGER, saved REAL,
                  PRIMARY KEY(participant,exposure,position),
                  FOREIGN KEY(participant,exposure) REFERENCES exposures(participant,exposure)
                );
            """)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db

    def pair(self, participant, signature, kind, settings, metrics, fallback):
        side = secrets.choice(("left", "right"))
        with self.connection() as db:
            db.execute(
                """INSERT INTO pairs
                (token,participant,signature,kind,settings,side,metrics,fallback)
                VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(participant,signature) DO NOTHING""",
                (
                    secrets.token_hex(16),
                    participant,
                    signature,
                    kind,
                    settings,
                    side,
                    json.dumps(metrics),
                    fallback,
                ),
            )
            return db.execute(
                "SELECT * FROM pairs WHERE participant=? AND signature=?",
                (participant, signature),
            ).fetchone()

    def vote(self, participant, vote):
        with self.connection() as db:
            db.execute(
                """UPDATE pairs SET choice=?, relevance=?, diversity=?
                WHERE token=? AND participant=? AND choice IS NULL""",
                (vote.choice, vote.relevance, vote.diversity, vote.pair, participant),
            )
            row = db.execute(
                "SELECT * FROM pairs WHERE token=? AND participant=?",
                (vote.pair, participant),
            ).fetchone()
            if row is None:
                raise accounts._error(404, "Пара не найдена.")
            return _result(row)

    def event(self, token, event, catalogue):
        now = time.time()
        participant = _digest(token)
        with self.connection() as db:
            if isinstance(event, Exposure):
                variant = "personal" if int(token[-1], 16) % 2 else "normal"
                if (
                    event.variant != variant
                    or len(set(event.items)) != len(event.items)
                    or any(key not in catalogue for key in event.items)
                    or event.offset + len(event.items) > 100
                    or (event.error and event.items)
                ):
                    raise accounts._error(422, "Некорректный показ.")
                db.execute(
                    """INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(participant,exposure) DO NOTHING""",
                    (
                        participant,
                        event.exposure,
                        event.session,
                        variant,
                        now,
                        json.dumps(event.items),
                        event.offset,
                        event.elapsed,
                        event.ms,
                        event.fallback,
                        event.cached,
                        event.error,
                        event.reformulation,
                    ),
                )
            else:
                row = db.execute(
                    "SELECT items,offset FROM exposures WHERE participant=? AND exposure=?",
                    (participant, event.exposure),
                ).fetchone()
                if row is None or event.item not in (items := json.loads(row["items"])):
                    raise accounts._error(422, "Сохранение не связано с показом.")
                position = row["offset"] + items.index(event.item) + 1
                db.execute(
                    """INSERT INTO saves VALUES(?,?,?,?)
                    ON CONFLICT(participant,exposure,position) DO NOTHING""",
                    (participant, event.exposure, position, now),
                )
        return {"ok": True}


@router.post("/pair")
async def pair(request: Request):
    from src.api import rank_query

    token = _identity(request)
    options = await personal_api.parse(request)
    options.k = 20
    state = request.app.state
    engine = state.search
    arrived = time.perf_counter()

    def lookup():
        if getattr(engine, "personalizer", None) is None:
            raise accounts._error(409, "Нет векторов для сравнения.")
        control, variant, fallback, _ = personal_api.rank(
            request, options, True, arrived, rank_query
        )
        n = min(10, len(control), len(variant))
        if not n:
            raise accounts._error(
                422, "Нет подходящих мемов. Измените запрос или фильтр."
            )
        settings = json.dumps(
            {
                "scope": engine.meta["scope"],
                "mode": options.mode,
                "weight": options.weight,
                "categories": options.categories,
                "diversity": options.diversity,
                "centers": options.centers,
            },
            sort_keys=True,
        )
        signature = _digest(
            token, options.kind, options.q, options.emotion, settings, control, variant
        )
        row = state.personal_study.pair(
            _digest(token),
            signature,
            options.kind,
            settings,
            _metrics(engine.personalizer, control, variant),
            fallback,
        )
        left, right = (
            (variant, control) if row["side"] == "left" else (control, variant)
        )
        # No model scores or ranks in the card payload before voting.
        return {
            "pair": row["token"],
            "left": [{"id": key} for key in left[:n]],
            "right": [{"id": key} for key in right[:n]],
            "fallback": fallback,
            "voted": row["choice"] is not None,
            "result": _result(row),
        }

    return await anyio.to_thread.run_sync(
        lookup, limiter=getattr(engine, "search_slots", None)
    )


@router.post("/vote")
async def vote(request: Request):
    token = _identity(request)
    data = await _body(request, TypeAdapter(Vote))

    def record():
        accounts._check_tab(request, accounts.current_user(request))
        return request.app.state.personal_study.vote(_digest(token), data)

    return await anyio.to_thread.run_sync(record)


@router.post("/event")
async def event(request: Request):
    token = _identity(request)
    data = await _body(request, Event)
    state = request.app.state
    return await anyio.to_thread.run_sync(
        state.personal_study.event, token, data, state.search.catalogue.items
    )
