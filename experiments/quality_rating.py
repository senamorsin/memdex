"""One local rater, a blinded queue and an append-only SQLite vote history."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/quality_pilot/manifest.json"
IMAGES = Path.home() / "Downloads/memachh"
DATABASE = ROOT / "data/private/quality_ratings.sqlite3"
WEB = ROOT / "web"
PERMITS = ROOT / "data/quality_v1/questionnaires.json"


class Vote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    revision: int = Field(ge=0)
    answer: Literal[
        "fun_current",
        "flat_current",
        "fun_old",
        "flat_old",
        "fun_unsure",
        "flat_unsure",
        "skip",
        "flag",
    ]


def queue(manifest: Path, images: Path):
    raw = manifest.read_bytes()
    batch = json.loads(raw)
    if batch["version"] != 1 or not batch["items"]:
        raise ValueError("Expected a non-empty version 1 rating batch")
    files = {}
    for item in batch["items"]:
        key, name = item["id"], item["filename"]
        if not re.fullmatch(r"[a-f0-9]{64}", key) or key in files:
            raise ValueError("Invalid or duplicate image ID")
        if not re.fullmatch(r"[0-9]+\.jpg", name, re.IGNORECASE):
            raise ValueError("Invalid image filename")
        files[key] = images / name
    return files, hashlib.sha256(raw).hexdigest()


def questionnaire_permits():
    # The initial questionnaire uses its own reviewed manifest until screening is ready.
    if (
        not PERMITS.is_file()
        and not (ROOT / "results/quality_v1/questionnaires.json").exists()
    ):
        return None
    return PERMITS


def create_app(
    manifest: Path, images: Path, database: Path, *, blind=False, screening=None
):
    files, fingerprint = queue(manifest, images)
    held = set()
    if screening is not None:
        from src.content_filter import VERSION

        permits = json.loads(screening.read_bytes())
        rules = hashlib.sha256(
            (ROOT / "src/content_filter.py").read_bytes()
        ).hexdigest()
        if permits["version"] != VERSION or permits["rules"] != rules:
            raise ValueError("Re-screen the questionnaires after a policy change")
        allowed = permits["allowed"].get(fingerprint)
        if not isinstance(allowed, list) or not set(allowed) <= files.keys():
            raise ValueError("Missing or invalid clearance for this questionnaire")
        held = files.keys() - set(allowed)
        if blind and held:
            raise ValueError("Cannot change a blind comparison in progress")
        files = {k: v for k, v in files.items() if k not in held}
    database.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    database.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(database)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS votes (
                id TEXT NOT NULL, revision INTEGER NOT NULL,
                answer TEXT NOT NULL, funny INTEGER, current INTEGER,
                saved_at TEXT NOT NULL, manifest_hash TEXT NOT NULL,
                PRIMARY KEY(id, revision)
            );
            CREATE VIEW IF NOT EXISTS latest_votes AS
                SELECT v.* FROM votes v
                JOIN (SELECT id, max(revision) AS revision FROM votes GROUP BY id)
                USING (id, revision);
        """)
        if blind:
            db.execute("""
                CREATE TABLE IF NOT EXISTS locked_studies (
                    manifest_hash TEXT PRIMARY KEY, locked_at TEXT NOT NULL, answers TEXT NOT NULL
                )
            """)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    app.mount("/ui", StaticFiles(directory=WEB / "ui"), name="ui")
    app.mount("/assets", StaticFiles(directory=WEB / "rating"), name="assets")

    @app.middleware("http")
    async def private(request, call_next):
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Content-Security-Policy": (
                    "default-src 'self'; frame-ancestors 'self'; "
                    "base-uri 'none'; form-action 'none'; object-src 'none'"
                ),
                "Cross-Origin-Resource-Policy": "same-origin",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            }
        )
        return response

    @app.get("/")
    def page():
        return FileResponse(WEB / "rating/index.html")

    @app.get("/api/state")
    def state():
        with closing(sqlite3.connect(database)) as db:
            answers = {
                key: (answer, rev)
                for key, answer, rev in db.execute(
                    "SELECT id, answer, revision FROM latest_votes WHERE manifest_hash=?",
                    (fingerprint,),
                )
            }
            locked = (
                blind
                and db.execute(
                    "SELECT 1 FROM locked_studies WHERE manifest_hash=?", (fingerprint,)
                ).fetchone()
                is not None
            )
        return {
            "blind": blind,
            "locked": locked,
            "withheld": len(held),
            "withheld_rated": sum(
                k in held and vote not in ("skip", "flag")
                for k, (vote, _) in answers.items()
            ),
            "items": [
                {"id": key, "answer": answer, "revision": revision}
                for key in files
                for answer, revision in [answers.get(key, (None, 0))]
            ],
        }

    @app.get("/image/{key}")
    def picture(key: str):
        path = files.get(key)
        if path is None or path.is_symlink() or not path.is_file():
            raise HTTPException(404)
        with closing(sqlite3.connect(database)) as db:
            if db.execute(
                "SELECT 1 FROM votes WHERE id=? AND answer='flag'", (key,)
            ).fetchone():
                raise HTTPException(404)
        try:
            content = path.read_bytes()
        except OSError:
            raise HTTPException(404) from None
        if hashlib.sha256(content).hexdigest() != key:
            raise HTTPException(404)
        return Response(content, media_type="image/jpeg")

    @app.post("/api/rate")
    def rate(vote: Vote, x_memdex: str | None = Header(default=None)):
        if x_memdex != "rating":
            raise HTTPException(403)
        if vote.id not in files:
            raise HTTPException(404)
        funny = current = None
        if vote.answer not in ("skip", "flag"):
            humor, freshness = vote.answer.split("_")
            funny = int(humor == "fun")
            current = {"current": 1, "old": 0, "unsure": None}[freshness]
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if (
                blind
                and vote.answer != "flag"
                and db.execute(
                    "SELECT 1 FROM locked_studies WHERE manifest_hash=?", (fingerprint,)
                ).fetchone()
            ):
                raise HTTPException(409, "Сравнение уже завершено")
            last = db.execute(
                "SELECT revision, answer, manifest_hash FROM votes WHERE id=? ORDER BY revision DESC LIMIT 1",
                (vote.id,),
            ).fetchone() or (0, None, fingerprint)
            if last[0] != vote.revision or last[1] == "flag" or last[2] != fingerprint:
                raise HTTPException(409, "Ответ изменился в другой вкладке")
            revision = vote.revision + 1
            db.execute(
                "INSERT INTO votes(id, revision, answer, funny, current, saved_at, manifest_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    vote.id,
                    revision,
                    vote.answer,
                    funny,
                    current,
                    datetime.now(UTC).isoformat(),
                    fingerprint,
                ),
            )
        return {"id": vote.id, "answer": vote.answer, "revision": revision}

    if blind:

        @app.post("/api/finalize")
        def finalize(
            revisions: dict[str, int], x_memdex: str | None = Header(default=None)
        ):
            if x_memdex != "rating":
                raise HTTPException(403)
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute(
                    "SELECT 1 FROM locked_studies WHERE manifest_hash=?", (fingerprint,)
                ).fetchone():
                    return {"locked": True}
                db.row_factory = sqlite3.Row
                votes = [
                    dict(row)
                    for row in db.execute(
                        "SELECT id, revision, answer, funny, current FROM latest_votes WHERE manifest_hash=?",
                        (fingerprint,),
                    )
                ]
                if set(revisions) != files.keys() or revisions != {
                    v["id"]: v["revision"] for v in votes
                }:
                    raise HTTPException(409, "Проверь ответы перед завершением")
                db.execute(
                    "INSERT INTO locked_studies VALUES (?, ?, ?)",
                    (fingerprint, datetime.now(UTC).isoformat(), json.dumps(votes)),
                )
            return {"locked": True}

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        create_app(MANIFEST, IMAGES, DATABASE, screening=questionnaire_permits()),
        host="127.0.0.1",
        port=8733,
        access_log=False,
        proxy_headers=False,
    )
