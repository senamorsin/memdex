"""Single-process FIFO for text replacement. Only catalogue images enter the worker."""
import io
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)
router = APIRouter()
PRIVATE = {"Cache-Control": "private, no-store"}


class Edit(BaseModel):
    parent: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{32}$")
    text: str = Field(min_length=1, max_length=64)
    left: float = Field(ge=0, le=1)
    top: float = Field(ge=0, le=1)
    right: float = Field(ge=0, le=1)
    bottom: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_edit(self):
        self.text = self.text.strip()
        if not self.text or not self.text.isprintable():
            raise ValueError("Введите одну строку текста")
        if self.right - self.left < .02 or self.bottom - self.top < .02:
            raise ValueError("Слишком маленькая область")
        return self


class Vpysano:
    name = "Вписано"

    def __init__(self):
        self.root = Path(os.getenv("VPYSANO_HOME", "../vpysano")).resolve()
        # Resolving a venv's python symlink would bypass its site-packages.
        self.python = Path(os.getenv("VPYSANO_PYTHON", sys.executable)).absolute()
        self.weights = Path(os.getenv("VPYSANO_LORA", "models/vpysano/russian/pytorch_lora_weights.safetensors")).resolve()
        self.config = self.root / "configs/infer_russian.yaml"

    @property
    def configured(self):
        return all(p.is_file() for p in (
            self.python, self.weights, self.config, self.root / "scripts/infer.py",
            self.root / "font/Arial_Unicode.ttf",
        ))

    def __call__(self, path, edit):
        with TemporaryDirectory(prefix="memdex-") as directory:
            tmp = Path(directory)
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            w, h = image.size
            x, y = int(edit.left * w), int(edit.top * h)
            r, b = round(edit.right * w), round(edit.bottom * h)
            image.save(tmp / "source.png")
            annotation = {
                "text": edit.text,
                "polygon": [[x, y], [r-1, y], [r-1, b-1], [x, b-1]],
            }
            sample = {"img_name": "source.png", "width": w, "height": h,
                      "caption": "", "annotations": [annotation]}
            manifest = tmp / "annotations.json"
            manifest.write_text(json.dumps({"data_list": [sample]}), encoding="utf-8")
            subprocess.run([
                str(self.python), "-m", "scripts.infer", "--config_path", str(self.config),
                "--model_path", str(self.weights), "--json_path", str(manifest),
                "--image_root", directory, "--output_dir", directory, "--batch_size", "1",
            ], cwd=self.root, check=True, timeout=900)
            # The runner writes square JPEGs. Keep every unselected pixel intact.
            box = (x, y, r, b)
            with Image.open(tmp / "source_0.jpg") as prediction:
                patch = prediction.convert("RGB").resize(image.size, Image.Resampling.LANCZOS)
                image.paste(patch.crop(box), box)
            output = io.BytesIO()
            image.save(output, "PNG")
            return output.getvalue()


@dataclass
class Job:
    path: str
    edit: Edit
    state: str = "queued"
    result: bytes = b""
    expires: float = 0
    source: bytes | None = None
    checked: tuple[object, str] | None = None
    owner: int | None = None
    submitted_at: float = field(default_factory=time.time)

    def input_image(self):
        if self.checked is not None:
            search, key = self.checked
            if (
                key not in search.catalogue.items
                or not search.cleared
                or not search.cleared.get(key)
                or search.records[key].get("image_path") != self.path
            ):
                raise ValueError("Catalogue image no longer available")
            if self.source is None:
                # The standalone editor has no previews module. Only full screened
                # catalogues need a checked read, deferred until a worker is free.
                from src.previews import read

                data, _ = read(search, key)
                return io.BytesIO(data)
        return io.BytesIO(self.source) if self.source is not None else self.path


class EditQueue:
    def __init__(self, generate, capacity=32, ttl=3600, byte_limit=256 << 20, *, workers=None, achievements=None):
        if workers is None:
            configured = getattr(generate, "workers", 1)
            workers = configured if type(configured) is int else 1
        if type(workers) is not int or not 1 <= workers <= 8:
            raise ValueError("Edit workers must be an integer between 1 and 8")
        self.generate = generate
        self.achievements = achievements
        self.capacity = capacity
        self.ttl = ttl
        self.byte_limit = byte_limit
        self.jobs = OrderedDict()
        self.condition = threading.Condition()
        self.closed = False
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(workers)]
        self.thread = self.threads[0]  # Compatibility with single-worker callers.
        for thread in self.threads:
            thread.start()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        # Drain accepted work, keeping the existing one-second shutdown budget.
        deadline = time.monotonic() + 1
        for thread in self.threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))

    def _active(self):
        return [key for key, job in self.jobs.items() if not job.expires]

    def _expire(self):
        now = time.monotonic()
        size = 0
        for key, job in reversed(list(self.jobs.items())):
            if job.expires and job.expires <= now:
                del self.jobs[key]
            elif job.expires:
                size += len(job.result)
                if size > self.byte_limit:
                    del self.jobs[key]

    def submit(self, path, edit, *, checked=None, owner=None):
        with self.condition:
            if self.closed or len(self._active()) >= self.capacity:
                raise HTTPException(429, "Очередь заполнена. Попробуйте позже.", headers={"Retry-After": "30"})
            source = None
            if edit.parent:
                self._expire()
                previous = self.jobs.get(edit.parent)
                if not previous or previous.path != path or previous.state != "done":
                    raise HTTPException(409, "Предыдущая версия недоступна. Скачайте результат или начните с оригинала.")
                source = previous.result
            key = secrets.token_urlsafe(24)
            self.jobs[key] = Job(path, edit, source=source, checked=checked, owner=owner)
            self.condition.notify()
            return key

    def read(self, key, result=False):
        with self.condition:
            self._expire()
            job = self.jobs.get(key)
            if not job:
                raise HTTPException(404, "Задание не найдено или срок хранения истёк.")
            if result:
                if job.state != "done":
                    raise HTTPException(409, "Результат недоступен")
                return Response(job.result, media_type="image/png", headers=PRIVATE)
            ahead = self._active().index(key) if job.state == "queued" else 0
            status = {"state": job.state, "ahead": ahead}
            if job.edit.parent:
                status["parent"] = job.edit.parent
            return status

    def saved(self, key, user_id):
        # A shareable result URL does not transfer achievement credit.
        with self.condition:
            self._expire()
            job = self.jobs.get(key)
            if not job or job.owner != user_id or job.state != "done":
                raise HTTPException(404, "Готовая правка не найдена в этом аккаунте.")
        self.achievements.saved(user_id, key)

    def _work(self):
        while True:
            with self.condition:
                self._expire()
                # Claim exactly one pending job while holding the queue lock.
                key = next((k for k, job in self.jobs.items() if job.state == "queued"), None)
                if key is None:
                    if self.closed:
                        return
                    self.condition.wait(60)
                    continue
                job = self.jobs[key]
                job.state = "running"
            try:
                data = self.generate(job.input_image(), job.edit)
                if len(data) > self.byte_limit:
                    raise ValueError("Result exceeds cache limit")
            except Exception:
                logger.exception("Meme editing failed")
                data = b""
            if data and job.owner is not None and self.achievements is not None:
                # Persist the completed step before making its result available
                # for a second edit. Never hold the queue lock during DB writes.
                try:
                    self.achievements.edit(
                        job.owner, key, job.edit.parent, job.edit.text, job.submitted_at
                    )
                except Exception:
                    logger.exception("Could not save editing progress")
            with self.condition:
                job.source = None
                job.checked = None
                job.result = data
                job.state = "done" if data else "failed"
                job.expires = time.monotonic() + self.ttl
                # Evict by completion order even when a newer edit finishes first.
                self.jobs.move_to_end(key)
                del data, job


@router.get("/editor")
def editor():
    return FileResponse("web/editor.html", headers={**PRIVATE, "Referrer-Policy": "no-referrer"})


@router.get("/api/editor")
def editor_info(request: Request):
    queue = request.app.state.edits
    engine = queue.generate
    info = {"name": engine.name}
    if getattr(engine, "device", None) in ("cpu", "cuda"):
        info.update(device=engine.device, workers=len(queue.threads))
        if engine.device == "cuda":
            info.update(gpus=engine.gpus, sessions_per_gpu=engine.workers // engine.gpus)
        if getattr(engine, "remote", False) is True:
            info["remote"] = True
    return info


@router.post("/api/meme/{id}/edits", status_code=202)
def create_edit(id: str, edit: Edit, request: Request):
    state = request.app.state
    if id not in state.search.catalogue.items:
        raise HTTPException(404, "Мем не найден")
    if not state.edits.generate.configured:
        raise HTTPException(503, "Редактор пока не настроен на сервере.")
    owner = None
    if "x-memdex-user" in request.headers and getattr(state, "accounts", None) is not None:
        # The standalone editor runs without the accounts module.
        from src.accounts import require_user

        owner = require_user(request)
    checked = (state.search, id) if getattr(state.search, "cleared", None) is not None else None
    return {"job": state.edits.submit(state.search.records[id]["image_path"], edit, checked=checked, owner=owner)}


@router.get("/api/edits/{key}")
def edit_status(key: str, request: Request, response: Response):
    response.headers.update(PRIVATE)
    return request.app.state.edits.read(key)


@router.get("/api/edits/{key}/result")
def edit_result(key: str, request: Request):
    return request.app.state.edits.read(key, result=True)
