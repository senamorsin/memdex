"""Private per-participant queues on Wi-Fi, with a separate loopback-only host panel."""

import hashlib
import hmac
import json
import secrets
import socket
import sqlite3
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from experiments.lan import LOOPBACK, LocalOnly, lan_interface
from experiments.lan_qr import make_qr
from experiments.quality_rating import ROOT, WEB, Vote

PARTICIPANTS = 8737
ORGANIZER = 8738
DATABASE = ROOT / "data/private/team_ratings.sqlite3"


class Study:
    def __init__(self, manifest, database=DATABASE):
        self.database = database
        self.files = manifest["files"]
        self.people = manifest["people"]
        fingerprint = hashlib.sha256(json.dumps(self.people).encode()).hexdigest()
        database.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if database.is_symlink():
            raise ValueError("Invalid database")
        database.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(database)) as db, db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS study (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), fingerprint TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS participants (
                    person INTEGER PRIMARY KEY, token TEXT UNIQUE NOT NULL
                );
                CREATE TABLE IF NOT EXISTS votes (
                    person INTEGER NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
                    answer TEXT NOT NULL, funny INTEGER, current INTEGER, saved_at TEXT NOT NULL,
                    PRIMARY KEY(person, id, revision)
                );
                CREATE INDEX IF NOT EXISTS reports ON votes(id) WHERE answer='flag';
                CREATE VIEW IF NOT EXISTS latest_votes AS
                    SELECT * FROM votes JOIN
                    (SELECT person, id, MAX(revision) AS revision FROM votes GROUP BY person, id)
                    USING (person, id, revision);
            """)
            db.execute("BEGIN IMMEDIATE")
            stamp = db.execute("SELECT fingerprint FROM study").fetchone()
            if stamp is None:
                db.execute("INSERT INTO study VALUES (1, ?)", (fingerprint,))
                db.executemany(
                    "INSERT INTO participants VALUES (?, ?)",
                    [
                        (i, secrets.token_urlsafe(24))
                        for i in range(1, len(self.people) + 1)
                    ],
                )
            elif stamp[0] != fingerprint:
                raise ValueError("Refusing to reassign an existing study")
            self.tokens = dict(db.execute("SELECT person, token FROM participants"))
        if set(self.tokens) != set(range(1, len(self.people) + 1)):
            raise ValueError("Incomplete participant roster")
        # Even shared images have different public identifiers in each questionnaire.
        self.invites = {}
        for person, token in self.tokens.items():
            cards = {
                hmac.digest(token.encode(), key.encode(), "sha256").hex(): key
                for key in self.people[person - 1]
            }
            self.invites[token] = (person, cards)

    def roster(self, token):
        if token not in self.invites:
            raise HTTPException(404)
        return self.invites[token]

    def card(self, token, opaque):
        person, cards = self.roster(token)
        if opaque not in cards:
            raise HTTPException(404)
        return person, cards[opaque]

    def state(self, token):
        person, cards = self.roster(token)
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("BEGIN")
            answers = {
                k: (a, r)
                for k, a, r in db.execute(
                    "SELECT id,answer,revision FROM latest_votes WHERE person=?",
                    (person,),
                )
            }
            held = {
                r[0] for r in db.execute("SELECT id FROM votes WHERE answer='flag'")
            }
        return {
            "participant": person,
            "blind": False,
            "locked": False,
            "total": len(cards),
            "items": [
                {
                    "id": opaque,
                    "answer": "flag" if k in held else answer,
                    "revision": revision,
                }
                for opaque, k in cards.items()
                for answer, revision in [answers.get(k, (None, 0))]
            ],
        }

    def picture(self, token, opaque):
        _, key = self.card(token, opaque)
        with closing(sqlite3.connect(self.database)) as db:
            if reported(db, key):
                raise HTTPException(404)
        path = Path(self.files[key])
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404)
        try:
            raw = path.read_bytes()
        except OSError:
            raise HTTPException(404) from None
        if hashlib.sha256(raw).hexdigest() != key:
            raise HTTPException(404)
        return Response(raw, media_type="image/jpeg")

    def rate(self, token, vote):
        person, key = self.card(token, vote.id)
        funny = current = None
        if vote.answer not in ("flag", "skip"):
            humor, freshness = vote.answer.split("_")
            funny = int(humor == "fun")
            current = {"current": 1, "old": 0, "unsure": None}[freshness]
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT coalesce(max(revision),0) FROM votes WHERE person=? AND id=?",
                (person, key),
            ).fetchone()[0]
            if previous != vote.revision or reported(db, key):
                raise HTTPException(409, "Карточка изменилась")
            revision = previous + 1
            db.execute(
                "INSERT INTO votes VALUES (?,?,?,?,?,?,?)",
                (
                    person,
                    key,
                    revision,
                    vote.answer,
                    funny,
                    current,
                    datetime.now(UTC).isoformat(),
                ),
            )
        return {"id": vote.id, "revision": revision, "answer": vote.answer}


def reported(db, key):
    return (
        db.execute(
            "SELECT 1 FROM votes WHERE id=? AND answer='flag'", (key,)
        ).fetchone()
        is not None
    )


def base_app(assets):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/ui", StaticFiles(directory=WEB / "ui"))
    app.mount("/assets", StaticFiles(directory=WEB / assets))

    @app.middleware("http")
    async def private(request, call_next):
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Robots-Tag": "noindex, nofollow",
            }
        )
        return response

    return app


def participant_app(study):
    app = base_app("rating")

    @app.get("/r/{token}/")
    def page(token: str):
        study.roster(token)
        return FileResponse(WEB / "rating/index.html")

    @app.get("/r/{token}/api/state")
    def state(token: str):
        return study.state(token)

    @app.get("/r/{token}/image/{opaque}")
    def image(token: str, opaque: str):
        return study.picture(token, opaque)

    @app.post("/r/{token}/api/rate")
    def rate(token: str, vote: Vote, x_memdex: str | None = Header(default=None)):
        if x_memdex != "rating":
            raise HTTPException(403)
        return study.rate(token, vote)

    return app


def organizer_app(study, address):
    app = base_app("team")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[LOOPBACK, "localhost"])
    urls = {
        i: f"http://{address}:{PARTICIPANTS}/r/{token}/"
        for i, token in study.tokens.items()
    }
    qr_codes = {}
    shared = len(set.intersection(*(set(queue) for queue in study.people)))

    @app.get("/")
    def page():
        return FileResponse(WEB / "team/index.html")

    @app.get("/api/team")
    def team():
        participants = []
        for i, token in study.tokens.items():
            answers = [r["answer"] for r in study.state(token)["items"]]
            participants.append(
                {
                    "number": i,
                    "url": urls[i],
                    "total": len(answers),
                    "rated": sum(a not in (None, "skip", "flag") for a in answers),
                    "flagged": answers.count("flag"),
                    "skipped": answers.count("skip"),
                }
            )
        return {
            "participants": participants,
            "shared": shared,
            "unique": len(study.people[0]) - shared,
            "images": len(study.files),
            "network": "lan",
        }

    @app.get("/qr/{person}.png")
    def qr(person: int):
        if person not in urls:
            raise HTTPException(404)
        if person not in qr_codes:
            buffer = BytesIO()
            make_qr(urls[person]).save(buffer, "PNG")
            qr_codes[person] = buffer.getvalue()
        return Response(qr_codes[person], media_type="image/png")

    return app


def serve():
    from experiments.quality.team_sample import load_manifest

    interface = lan_interface()
    study = Study(load_manifest())
    member = LocalOnly(participant_app(study), interface)
    admin = organizer_app(study, interface.ip)

    async def dispatch(scope, receive, send):
        # Decide by the actual listening socket, never by client-supplied headers.
        application = admin if scope["server"] == (LOOPBACK, ORGANIZER) else member
        await application(scope, receive, send)

    config = uvicorn.Config(
        dispatch,
        lifespan="off",
        access_log=False,
        proxy_headers=False,
        server_header=False,
        ws="none",
    )
    with ExitStack() as stack:
        sockets = []
        for pair in [(LOOPBACK, ORGANIZER), (str(interface.ip), PARTICIPANTS)]:
            sock = stack.enter_context(
                socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            )
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(pair)
            sockets.append(sock)
        uvicorn.Server(config).run(sockets=sockets)


if __name__ == "__main__":
    serve()
