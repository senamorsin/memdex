"""Single-process FIFO for Vpysano. Only catalogue images enter the worker."""
import io
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, model_validator

from src import clearance

router = APIRouter()
PRIVATE = {"Cache-Control": "private, no-store"}


class Edit(BaseModel):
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
    adult: bool = False


class EditQueue:
    def __init__(self, generate, capacity=32, ttl=3600, byte_limit=256 << 20):
        self.generate = generate
        self.capacity = capacity
        self.ttl = ttl
        self.byte_limit = byte_limit
        self.jobs = {}
        self.condition = threading.Condition()
        self.closed = False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join(timeout=1)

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

    def submit(self, path, edit, *, adult=False):
        with self.condition:
            if self.closed or len(self._active()) >= self.capacity:
                raise HTTPException(429, "Очередь заполнена. Попробуйте позже.", headers={"Retry-After": "30"})
            key = secrets.token_urlsafe(24)
            self.jobs[key] = Job(path, edit, adult=adult)
            self.condition.notify()
            return key

    def read(self, key, result=False, *, allow_adult=False):
        with self.condition:
            self._expire()
            job = self.jobs.get(key)
            if not job or (job.adult and not allow_adult):
                raise HTTPException(404, "Задание не найдено или срок хранения истёк.")
            if result:
                if job.state != "done":
                    raise HTTPException(409, "Результат недоступен")
                return Response(job.result, media_type="image/png", headers=PRIVATE)
            ahead = self._active().index(key) if job.state == "queued" else 0
            status = {"state": job.state, "ahead": ahead}
            if job.adult:
                status["adult"] = True
            return status

    def _work(self):
        while True:
            with self.condition:
                self._expire()
                if self.closed:
                    return
                active = self._active()
                if not active:
                    self.condition.wait(60)
                    continue
                job = self.jobs[active[0]]
                job.state = "running"
            try:
                data = self.generate(job.path, job.edit)
                if len(data) > self.byte_limit:
                    raise ValueError("Result exceeds cache limit")
            except Exception:
                logging.exception("Vpysano inference failed")
                data = b""
            with self.condition:
                job.result = data
                job.state = "done" if data else "failed"
                job.expires = time.monotonic() + self.ttl
                del data


@router.get("/editor")
def editor():
    return FileResponse("web/editor.html", headers={**PRIVATE, "Referrer-Policy": "no-referrer"})


@router.post("/api/meme/{id}/edits", status_code=202)
def create_edit(id: str, edit: Edit, request: Request):
    state = request.app.state
    engine = clearance.for_request(state.search, request)
    if id not in engine.catalogue.items:
        raise HTTPException(404, "Мем не найден")
    if not state.edits.generate.configured:
        raise HTTPException(503, "Модель «Вписано» пока не настроена на сервере.")
    adult = id not in state.search.catalogue.items
    return {"job": state.edits.submit(engine.records[id]["image_path"], edit, adult=adult)}


@router.get("/api/edits/{key}")
def edit_status(key: str, request: Request, response: Response):
    response.headers.update(PRIVATE)
    return request.app.state.edits.read(key, allow_adult=request.cookies.get("memdex_age") == "adult")


@router.get("/api/edits/{key}/result")
def edit_result(key: str, request: Request):
    return request.app.state.edits.read(key, result=True, allow_adult=request.cookies.get("memdex_age") == "adult")
