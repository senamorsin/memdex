"""Small LAN-only study of eight humour dimensions, independent of the search server."""

import hashlib
import json
import os
import random
import secrets
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import pyarrow.parquet as pq
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.staticfiles import StaticFiles

from experiments.lan import lan_interface, serve_lan
from src import clearance

FOLDER = Path("data/humor50")
CODES = Path("data/private/humor50.json")
FACETS = Path("data/full/facets.parquet")
PORT = 8732
PEOPLE = range(1, 6)
SIZE = 50
CRITERIA = {
    "surprise": ("Неожиданность", "Насколько неожиданна развязка?"),
    "incongruity": ("Несоответствие", "Насколько реальность расходится с ожиданиями?"),
    "resolution": ("Разгадка", "Насколько осмысленно объясняется противоречие?"),
    "relatability": ("Узнаваемость", "Насколько тебе знакома эта ситуация из жизни?"),
    "multimodal_interaction": (
        "Картинка и текст",
        "Насколько шутка зависит от сочетания картинки и текста?",
    ),
    "cultural_reference": (
        "Культурная отсылка",
        "Насколько явно здесь есть отсылка к культуре, событию или другому мему?",
    ),
    "absurdity": ("Абсурдность", "Насколько сильно нарушена привычная логика?"),
    "fluency": ("Лёгкость восприятия", "Насколько легко понять шутку с первого раза?"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    """Replace a complete snapshot atomically, never truncate a participant's answers."""
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        try:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def section_path(folder, number):
    return folder / "ratings" / f"{number:02d}.json"


def approved():
    allowed = {
        r["id"]: r["sha256"]
        for r in pq.read_table(
            FACETS, columns=["id", "sha256", "visible", "adult", "review"]
        ).to_pylist()
        if r["visible"] and not r["review"] and r["adult"] is None
    }
    if clearance.enabled():
        screened = clearance.screened(clearance.overlay("full"), FACETS)
        allowed = {k: v for k, v in allowed.items() if screened.get(k) == v}
    return allowed


def approvals_version():
    extra = (
        clearance.overlay("full").stat().st_mtime_ns if clearance.enabled() else None
    )
    return FACETS.stat().st_mtime_ns, extra


def assignments(ids, number):
    # Each meme occurs once in each block (1–10, 11–20, ...) across the five people.
    rng = random.Random(531104)
    order = list(ids)
    rng.shuffle(order)
    start = (number - 1) * 10
    order = order[start:] + order[:start]
    rng.seed(1866 + number)
    return [k for i in range(0, SIZE, 10) for k in rng.sample(order[i : i + 10], 10)]


def prepare(folder):
    ids = Path("experiments/humor_ids.txt").read_text().split()
    if len(set(ids)) != SIZE or len(ids) != SIZE:
        raise ValueError("Нужно ровно 50 разных мемов.")
    reviewed = set(
        pq.read_table(
            "data/validation5000/final/queries.parquet",
            columns=["target_meme_id"],
            filters=[("split", "=", "dev"), ("visually_reviewed", "=", True)],
        )["target_meme_id"].to_pylist()
    )
    allowed = approved()
    records = {
        r["id"]: r
        for r in pq.read_table(
            "data/full/memes.parquet", filters=[("id", "in", ids)]
        ).to_pylist()
    }
    if (
        not set(ids) <= reviewed
        or any(k not in records or allowed.get(k) != records[k]["sha256"] for k in ids)
        or len({records[k]["sha256"] for k in ids}) != SIZE
    ):
        raise ValueError(
            "Проверьте доступность, контрольные суммы и статус ручной проверки."
        )
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    (folder / "ratings").mkdir(exist_ok=True)
    images = {}
    for i, key in enumerate(ids, 1):
        info = records[key].copy()
        source = Path(info.pop("image_path"))
        info["image"] = f"images/{i:02d}_{key}{source.suffix}"
        dest = folder / info["image"]
        content = (dest if dest.exists() else source).read_bytes()
        if hashlib.sha256(content).hexdigest() != info["sha256"]:
            raise ValueError(f"Контрольная сумма не совпадает для {key}.")
        if not dest.exists():
            dest.write_bytes(content)
        images[key] = info
    manifest = {
        "schema": 1,
        "criteria": {k: list(v) for k, v in CRITERIA.items()},
        "scale": {"min": 0, "max": 10, "missing": None},
        "participants": len(PEOPLE),
        "source_split": "dev",
        "images": list(images.values()),
    }
    meta = folder / "manifest.json"
    if meta.exists() and read(meta) != manifest:
        raise ValueError("Состав исследования изменился. Текущие результаты сохранены.")
    if not meta.exists():
        write(meta, manifest)
    for n in PEOPLE:
        path = section_path(folder, n)
        order = assignments(ids, n)
        if path.exists():
            old = read(path)
            if old["number"] != n or [m["id"] for m in old["items"]] != order:
                raise ValueError("Порядок не совпадает с сохранённой анкетой.")
            continue
        write(
            path,
            {
                "number": n,
                "items": [
                    {
                        "id": key,
                        "image": images[key]["image"],
                        "position": pos,
                        "version": 0,
                        "scores": dict.fromkeys(CRITERIA),
                        "notes": {},
                        "explanation": "",
                        "complete": False,
                        "updated_utc": None,
                    }
                    for pos, key in enumerate(order, 1)
                ],
            },
        )
    (folder / "README.txt").write_text(
        "Memdex · 50 общих мемов, 5 участников, 8 признаков.\n"
        "manifest.json содержит критерии и источники. В images лежат копии изображений.\n"
        "В ratings/01.json … 05.json по одной анкете на участника. Для сопоставления "
        "используйте id. Порядок position различается между людьми. Путь image задан относительно этой папки.\n"
        "scores — целые 0–10, null означает отсутствие ответа. notes — пояснения к отдельным "
        "критериям, explanation — общий комментарий. complete означает, что все восемь оценок выставлены.\n"
        "version — номер сохранения, updated_utc — время последнего изменения по UTC.\n",
        encoding="utf-8",
    )


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    version: int = Field(ge=0)
    scores: dict[str, Annotated[int, Field(ge=0, le=10)] | None]
    notes: dict[str, Annotated[str, Field(max_length=1000)]]
    explanation: str = Field(max_length=2000)

    @model_validator(mode="after")
    def check_keys(self):
        if (
            self.scores.keys() != CRITERIA.keys()
            or not self.notes.keys() <= CRITERIA.keys()
        ):
            raise ValueError("Неизвестный или пропущенный критерий")
        return self


def create_app(folder: Path, codes: dict[str, str]):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()
    failed = {}
    manifest = read(folder / "manifest.json")
    files = {Path(m["image"]).name: m for m in manifest["images"]}
    visible = approved()
    modified = approvals_version()

    def authorize(request: Request, number: int):
        if number not in PEOPLE:
            raise HTTPException(404)
        code = request.headers.get("x-participant-code", "")
        peer = request.client.host
        now = time.monotonic()
        with lock:
            attempts = [t for t in failed.get(peer, []) if now - t < 60]
            if len(attempts) >= 12:
                raise HTTPException(429)
            if not secrets.compare_digest(code.encode(), codes[str(number)].encode()):
                failed[peer] = [*attempts, now]
                raise HTTPException(403)

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'"
        )
        if request.url.path == "/cards":
            response.headers["Content-Security-Policy"] += "; style-src 'unsafe-inline'"
        return response

    @app.get("/")
    def home():
        return FileResponse("web/humor/index.html")

    @app.get("/cards")
    def private_cards(request: Request):
        # Never serve the organizer's links through the Wi-Fi socket.
        path = CODES.with_suffix(".html")
        if (
            request.client.host != "127.0.0.1"
            or request.scope["server"][0] != "127.0.0.1"
            or request.url.hostname not in ("localhost", "127.0.0.1")
            or folder != FOLDER
            or not path.is_file()
        ):
            raise HTTPException(404)
        return FileResponse(path)

    app.mount("/assets", StaticFiles(directory="web/humor"))
    app.mount("/ui", StaticFiles(directory="web/ui"))

    @app.get("/images/{filename}")
    def image(filename: str):
        nonlocal modified, visible
        item = files.get(filename)
        with lock:
            current = approvals_version()
            if current != modified:
                visible, modified = approved(), current
            if item is None or visible.get(item["id"]) != item["sha256"]:
                raise HTTPException(404)
            if clearance.enabled() and not clearance.matches(
                folder / item["image"], item["sha256"]
            ):
                raise HTTPException(404)
        return FileResponse(folder / item["image"])

    @app.get("/api/sections")
    def progress():
        return [
            {
                "number": n,
                "done": sum(
                    m["complete"] for m in read(section_path(folder, n))["items"]
                ),
            }
            for n in PEOPLE
        ]

    @app.get("/api/sections/{number}")
    def section(number: int, request: Request):
        authorize(request, number)
        return {**read(section_path(folder, number)), "criteria": CRITERIA}

    @app.put("/api/sections/{number}/{position}", dependencies=[Depends(authorize)])
    def save(number: int, position: int, answer: Answer):
        if not 1 <= position <= SIZE:
            raise HTTPException(404)
        path = section_path(folder, number)
        with lock:
            state = read(path)
            item = state["items"][position - 1]
            if item["id"] != answer.id:
                raise HTTPException(409)
            values = answer.model_dump(exclude={"id", "version"})
            if all(item[k] == value for k, value in values.items()):
                return item  # Safe retry after a lost response.
            if item["version"] != answer.version:
                raise HTTPException(409)
            item.update(
                **values,
                version=item["version"] + 1,
                complete=None not in answer.scores.values(),
                updated_utc=datetime.now(UTC).isoformat(),
            )
            write(path, state)
            return item

    return app


def get_codes():
    if not CODES.exists():
        CODES.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pins = secrets.SystemRandom().sample(range(100000, 1000000), len(PEOPLE))
        write(CODES, {str(n): str(pin) for n, pin in zip(PEOPLE, pins)})
    return read(CODES)


if __name__ == "__main__":
    interface = lan_interface()
    prepare(FOLDER)
    print(f"Memdex · http://{interface.ip}:{PORT}/", flush=True)
    serve_lan(create_app(FOLDER, get_codes()), interface, PORT)
