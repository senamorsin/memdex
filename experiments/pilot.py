"""Opt-in pilot on the Sirius instance only. Raw events never have a read route."""
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

V2 = os.environ.get("MEMDEX_PILOT_V2") == "1"
ROOT = Path("run/sirius2" if V2 else "run/pilot")
DB = ROOT / "interactions.sqlite3"
DATA = json.loads((ROOT / "index.json").read_text("utf8"))
IDS = {row[0] for row in DATA["items"]}
router = APIRouter()


def connect():
    return sqlite3.connect(DB, timeout=8)


def init():
    with closing(connect()) as db, db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS events(
              visitor TEXT, stamp INTEGER, action TEXT, item TEXT, other TEXT,
              slot INTEGER, origin TEXT, nonce TEXT, UNIQUE(visitor,nonce)
            );
            CREATE INDEX IF NOT EXISTS actions ON events(action,item);
        """)


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    visitor: str = Field(pattern=r"^[a-f0-9]{32}$")
    nonce: str = Field(pattern=r"^[a-f0-9]{24}$")
    action: Literal["start","topic","pair","left","right","both","neither",
                    "finish","skip","view","open","save","remove","download",
                    "copy","share","similar","erase"]
    item: str = Field(default="", max_length=80)
    other: str = Field(default="", max_length=80)
    slot: int = Field(default=0, ge=0, le=20000)
    origin: Literal["quiz","feed","search","saved","similar","new","profile"]


@router.post("/pilot/event", status_code=204)
def event(e: Event, request: Request):
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403)
    if e.action in {"pair","left","right","both","neither"}:
        valid = e.item in DATA["rows"] and e.other in DATA["rows"] and e.item != e.other
    elif e.action == "topic":
        valid = e.item in DATA["topics"] and not e.other
    elif e.action in {"start","finish","skip","erase"}:
        valid = not e.item and not e.other
    else:
        valid = e.item in IDS and not e.other and e.origin != "quiz"
    if not valid:
        raise HTTPException(422)
    now = int(time.time())
    with closing(connect()) as db, db:
        if e.action == "erase":
            db.execute("DELETE FROM events WHERE visitor=?", (e.visitor,))
            return
        if db.execute("SELECT count(*) FROM events WHERE visitor=? AND stamp>?",
                      (e.visitor, now - 60)).fetchone()[0] >= 240:
            raise HTTPException(429)
        db.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?,?,?)",
                   (e.visitor, now, e.action, e.item, e.other, e.slot, e.origin, e.nonce))


@router.get("/pilot/popularity")
def popularity():
    # Legacy clients still request this endpoint. Give every item the same prior.
    return {}


@router.get("/pilot/image/{key}")
def image(key: str):
    if key not in IDS or not key.startswith("x"):
        raise HTTPException(404)
    return FileResponse(ROOT/"images"/(key[1:]+".jpg"),media_type="image/jpeg",
                        headers={"Cache-Control":"public, max-age=86400"})


@router.get("/pilot/index")
def index():
    return FileResponse(ROOT/"index.json",media_type="application/json")


@router.get("/play")
def play():
    return FileResponse("web/sirius2/index.html" if V2 else "web/play.html",headers={"Cache-Control":"no-store"})
