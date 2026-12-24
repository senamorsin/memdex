"""Private Memdex test instance. No TCP listener and no query database."""

import json
import os
import queue
import re
import threading
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from experiments.stand_export import PROFILE, sha
from src import api, facets
from src.mistral_query import MistralQueryEncoder
from src.normalize import normalize
from src.query_worker import load_encoder
from src.retrieval import Lexical, doc, join_matrix
from src.vision import unit

ROOT = Path(os.getenv("MEMDEX_STAND_CATALOGUE", "catalogue"))
CHANNELS = ("nf_ocr", "nf_desc", "nf_caption", "image")


def read_snapshot(root, expected):
    manifest = root / "manifest.json"
    if not expected or manifest.is_symlink() or sha(manifest) != expected:
        raise ValueError("Unrecognised deployment manifest")
    config = json.loads(manifest.read_text())
    files = {"records.json", "facets.parquet", "labels.parquet"} | {
        n + s for n in CHANNELS for s in (".json", ".npy")
    }
    if (
        config["version"] != 1
        or config["profile"] != sha(PROFILE)
        or set(config["files"]) != files
    ):
        raise ValueError("Unexpected deployment files")
    for name in files:
        p = root / name
        if p.is_symlink() or sha(p) != config["files"][name]:
            raise ValueError("Deployment file changed: " + name)
    records, cleared = {}, {}
    for r in json.loads((root / "records.json").read_text()):
        key = r["id"]
        name = r.pop("image")
        digest = r.pop("sha256")
        if (
            not re.fullmatch(r"[a-f0-9]{64}\.(?:jpe?g|png|webp)", name)
            or name.split(".")[0] != digest
        ):
            raise ValueError("Bad image name")
        path = root / "images" / name
        if key in records or path.is_symlink() or sha(path) != digest:
            raise ValueError("Duplicate or changed image")
        records[key] = {**r, "image_path": str(path), "source_url": None}
        cleared[key] = digest
    catalogue = facets.Catalogue(root / "facets.parquet", records, cleared=cleared)
    if catalogue.items.keys() != records.keys() or len(records) != config["count"]:
        raise ValueError("Ineligible deployment records")
    catalogue.add_labels(root / "labels.parquet", cleared, records)
    channels = {}
    for name in CHANNELS:
        keys = json.loads((root / (name + ".json")).read_text())
        x = np.load(root / (name + ".npy"), allow_pickle=False)
        if (
            x.shape != (len(keys), 1024 if name == "image" else 2048)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Bad vectors")
        if (
            len(set(keys)) != len(keys)
            or not set(keys) <= records.keys()
            or (name in {"image", "nf_desc"} and len(keys) != len(records))
        ):
            raise ValueError("Bad vector IDs")
        channels[name] = (keys, x)
    return catalogue, records, cleared, channels


class StandSearch(api.Search):
    def __init__(self):
        self.catalogue, self.records, self.cleared, channels = read_snapshot(
            ROOT, os.environ.get("MEMDEX_MANIFEST")
        )
        self.cpu = False
        self.lock = threading.RLock()
        self.meta = {"scope": "full", "model": "nf4"}
        self.final = None
        self.vec = {"ocr": channels["nf_ocr"], "desc": channels["nf_desc"]}
        self.vec["auto"] = join_matrix(self.vec["ocr"], self.vec["desc"], 0.4)
        self.lex = {
            "ocr": Lexical(
                [(k, doc(row, "ocr")) for k, row in self.records.items()], "lemma"
            )
        }
        self.related = channels["image"]
        self.related_index = {k: i for i, k in enumerate(self.related[0])}
        if os.getenv("MEMDEX_STAND_MODEL") == "fast":
            self.cpu = True
            self.meta["model"] = "fast"
            self.visual = {}
            self.encoder = self.image_query = self.hybrid = self.reranker = None
            self.batch_size = 1
            return
        self.visual = {
            "mistral": (
                "mistral",
                *self.related,
                {"method": "mistral-image-448-1024", "dimension": 1024},
            )
        }
        if os.getenv("MEMDEX_STAND_MODEL") == "mistral":
            # Smaller cards can host just the visual text tower. Never switch
            # to the NF4 worker or compare vectors across embedding spaces.
            self.meta["model"] = "mistral"
            self.encoder = MistralQueryEncoder()
            self.image_query = self.hybrid = self.reranker = None
            self.batch_size = 1
            self.search("кот", "auto", 4)
            return
        from experiments.stand_ranker import StandHybrid, make_chopper

        self.hybrid = StandHybrid(
            json.loads(PROFILE.read_text()), self.vec["desc"][0], channels
        )
        self.encoder = load_encoder("nf4")
        self.image_query = None
        try:
            self.image_query = MistralQueryEncoder()
            self.reranker = make_chopper()
            self.batch_size = int(os.environ.get("MEMDEX_BATCH", "8"))
            if not 1 <= self.batch_size <= 16:
                raise ValueError("Invalid batch size")
            self.pending = queue.Queue(maxsize=128)
            self.worker = threading.Thread(target=self.process, daemon=True)
            self.worker.start()
            self.search("кот", "auto", 4)
        except Exception:
            self.close()
            raise

    def close(self):
        if hasattr(self, "worker") and self.worker.is_alive():
            self.pending.put(None)
            self.worker.join()
        super().close()

    def _rank(self, q, mode, k, *, allowed=None):
        if self.meta["model"] == "fast":
            return self.adaptive.fast.search(q, mode, k, allowed)
        if self.meta["model"] == "mistral":
            if mode in ("rrf", "ocr", "bm25"):
                mode = "bm25"
            elif mode in ("auto", "mistral", "desc", "base"):
                mode = "mistral"
            else:
                raise HTTPException(400, "Канал недоступен на этом стенде")
        if mode == "rerank":
            raise HTTPException(400, "Используйте гибридный поиск на стенде")
        return super()._rank(q, mode, k, allowed=allowed)

    def search_fusion(self, q, rerank, allowed=None, shortlist=None):
        result = Future()
        try:
            self.pending.put_nowait((q, rerank, allowed, shortlist, result))
        except queue.Full:
            raise HTTPException(503, "Поиск занят. Попробуйте ещё раз.") from None
        return result.result(timeout=90)

    def process(self):
        # Drain only existing requests. A lone user never waits for a batch.
        while True:
            first = self.pending.get()
            if first is None:
                return
            batch = [first]
            last = False
            while len(batch) < self.batch_size:
                try:
                    row = self.pending.get_nowait()
                except queue.Empty:
                    break
                if row is None:
                    last = True
                    break
                batch.append(row)
            try:
                texts = [normalize(row[0]) for row in batch]
                with self.lock:
                    vectors = self.encoder.encode(texts, True)
                    images = unit(self.image_query.encode(texts, True), 1024)
                for (q, rerank, allowed, shortlist, future), text, image in zip(
                    batch, vectors, images, strict=True
                ):
                    ids, scores = self.hybrid.retrieve(text, image, allowed=allowed)
                    if shortlist is not None:
                        shortlist.set_result(tuple(ids))
                    if rerank:
                        ids = self.hybrid.rerank(
                            q, ids, scores, self.reranker, self.records
                        )
                    future.set_result(ids)
            except Exception as exc:  # noqa: BLE001 - resolve every waiting Future on worker failure
                for *_, future in batch:
                    if not future.done():
                        future.set_exception(exc)
            if last:
                return


@asynccontextmanager
async def lifespan(app):
    app.state.file_slots = anyio.CapacityLimiter(8)
    app.state.search = StandSearch()
    try:
        app.state.search.prepare_search()
        yield
    finally:
        if hasattr(app.state.search, "adaptive"):
            app.state.search.adaptive.close()
        app.state.search.close()


app = FastAPI(lifespan=lifespan, title="Memdex test")
# Reuse the production handlers. Their module holds the original app reference.
app.state = api.app.state
app.post("/api/search/image")(api.search_image)
app.post("/api/search")(api.personal_search)
app.mount("/ui", StaticFiles(directory="web/ui"), name="ui")
for path, handler in [
    ("/api/search", api.search),
    ("/api/tag", api.browse_tag),
    ("/api/meme/{id}", api.meme),
    ("/api/similar", api.similar),
]:
    app.get(path)(handler)


@app.get("/thumbnail/{id}")
async def thumbnail(id: str, width: int = api.previews.WIDTHS[0]):
    # Requests waiting for the GPU can occupy all of the default worker slots.
    return await anyio.to_thread.run_sync(
        api.thumbnail, id, width, limiter=app.state.file_slots
    )


@app.get("/image/{id}")
async def image(id: str):
    return await anyio.to_thread.run_sync(api.image, id, limiter=app.state.file_slots)


@app.get("/")
def home():
    html = (
        Path("web/index.html")
        .read_text()
        .replace(
            "Команда сохраняет текстовые запросы, чтобы улучшать поиск.",
            "Тестовый сервер · CPU. Запросы не сохраняются."
            if app.state.search.cpu
            else "Тестовый сервер · Chopper. Запросы не сохраняются."
            if app.state.search.reranker
            else "Тестовый сервер · Mistral. Запросы не сохраняются.",
        )
    )
    return HTMLResponse(
        html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
    )


@app.get("/api/info")
def info(response: Response):
    result = api.info(response)
    result.update(
        test_instance=True,
        file_slots=app.state.file_slots.total_tokens,
        ranker="chopper" if app.state.search.reranker else None,
        batch_size=app.state.search.batch_size,
        benchmark_available=False,
    )
    return result


if __name__ == "__main__":
    os.umask(0o077)
    directory = Path("run")
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o077:
        raise RuntimeError("Run directory must be private")
    uvicorn.run(
        app,
        uds=str(directory / "memdex.sock"),
        access_log=False,
        proxy_headers=False,
        server_header=False,
        timeout_keep_alive=20,
        ws="none",
    )
