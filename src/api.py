"""Memdex UI and API. The optional LAN listener is configured separately."""

import gzip
import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import Literal

import anyio
import numpy as np
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src import (
    accounts,
    achievements,
    catalogue_admin,
    clearance,
    duplicates,
    final_catalogue,
    flux_bridge,
    generation,
    personal_api,
    personal_study,
    previews,
    watermark_filter,
)
from src.adaptive import AdaptiveSearch, RerankUnavailable
from src.catalogue_visibility import Visibility
from src.editor import EditQueue, Vpysano
from src.editor import router as editor_router
from src.facets import PATH as FACETS_PATH
from src.facets import PUBLIC_KINDS, Catalogue
from src.image_search import MAX_BYTES, ImageIndex
from src.leaders import dev_rows, leaders
from src.normalize import normalize
from src.query_worker import load_encoder
from src.retrieval import Lexical, dense, doc, join_matrix, rrf
from src.search_log import SearchLog


def _take(ranked, allowed, k):
    if allowed is None:
        return ranked[:k]
    return list(islice((key for key in ranked if key in allowed), k))


class _LazyEdge:
    """Keep the original benchmark interface without loading ONNX for Chopper."""

    @cached_property
    def model(self):
        from src.rerank import Reranker

        return Reranker()

    def score(self, *args):
        return self.model.score(*args)

    def rerank(self, *args):
        return self.model.rerank(*args)


class CatalogueData:
    def __init__(self, scope):
        root = Path("artifacts/indexes") / scope
        self.meta = json.loads((root / "meta.json").read_text())
        # A browser's age declaration never selects a different catalogue.
        layer = clearance.overlay(scope)
        self.cleared = (
            clearance.screened(layer, self.meta["file"])
            if clearance.enabled() or layer.exists()
            else None
        )
        fields = [
            "id",
            "image_path",
            "source_url",
            "ocr_raw",
            "caption",
            "meaning",
            "tags",
            "language",
            "use_cases",
        ]
        self.records = {
            r["id"]: r
            for r in pq.read_table(self.meta["file"], columns=fields).to_pylist()
        }
        aliases = {}
        self.unique_count = None
        if scope == "full" and duplicates.UNIQUE.is_file():
            table = pq.read_table(duplicates.UNIQUE)
            source = pq.read_table(
                self.meta["file"], columns=["id", "sha256"]
            ).to_pylist()
            aliases, _, texts = duplicates.validate(table, source)
            self.unique_count = table.num_rows
            if self.cleared is None:
                raise ValueError("Deduplicated catalogue requires screening")
            for key, hold in zip(
                table["id"].to_pylist(), table["reported"].to_pylist(), strict=True
            ):
                if hold is not False:
                    self.cleared.pop(key, None)
            for key, text in texts.items():
                self.records[key]["ocr_raw"] = text
        self.catalogue = Catalogue(
            FACETS_PATH if scope == "full" else None,
            self.records,
            cleared=self.cleared,
            aliases=aliases,
        )
        self.watermark_count = (
            watermark_filter.apply(self.catalogue, self.cleared)
            if scope == "full"
            else 0
        )
        self.final = None
        if scope == "full":
            self.final = final_catalogue.load(
                self.catalogue, self.cleared, self.meta["file"]
            )
        if self.final is not None:
            self.catalogue.exclude(self.final.excluded)
            self.catalogue.items.update(dict.fromkeys(self.final.records))
            self.records.update(self.final.records)
            self.cleared.update(self.final.hashes)
            self.catalogue.add_labels(
                final_catalogue.CURRENT / "labels.parquet", self.cleared, self.records
            )


class Search(CatalogueData):
    def __init__(self, scope):
        super().__init__(scope)
        root = Path("artifacts/indexes") / scope
        self.cpu = os.getenv("CUDA_VISIBLE_DEVICES") == ""
        only_bge = self.cpu and os.getenv("MEMDEX_CPU_ALL") != "1"
        if self.meta["model"] == "nf4" and only_bge:
            # GPU is reserved for offline generation. Use both queries and documents from BGE.
            compatibility = self.meta["canonical"]
            self.meta.update(
                model=compatibility["model"], vectors=compatibility["vectors"]
            )
        self.lock = threading.RLock()
        self.image_query = None
        self.lex = {}
        self.vec = {}
        for name in ("ocr", "desc"):
            if name not in self.meta["fields"]:
                continue
            if self.final is not None or (
                self.unique_count is not None and name == "ocr"
            ):
                self.lex[name] = Lexical(
                    [(k, doc(self.records[k], name)) for k in self.catalogue.items],
                    "lemma",
                )
            else:
                self.lex[name] = Lexical.load(root / name)
            folder = Path(self.meta["vectors"]) / name
            model = self.meta["model"] + ("_desc" if name == "desc" else "")
            self.vec[name] = self._vectors(folder, model, partial=name == "ocr")
        if "desc" in self.vec:
            method = self.meta["method"]
            weight = (
                int(method.split("mix")[1].split(":")[0]) / 100
                if "mix" in method
                else 0
            )
            self.vec["auto"] = join_matrix(self.vec["ocr"], self.vec["desc"], weight)
        else:
            self.vec["auto"] = self.vec["ocr"]
        self.quality_records = {}
        if (
            scope == "validation"
            and self.meta["model"] == "nf4"
            and Path("results/dev/all_procedures.csv").exists()
        ):
            self.load_unconstrained(leaders(dev_rows())["quality"])
        self.reranker = None
        rerank_path = Path("experiments/rerank_frozen.json")
        if rerank_path.exists() and "desc" in self.vec:
            cfg = json.loads(rerank_path.read_text())
            if (
                all(self.meta[k] == cfg[k] for k in ("model", "vlm", "ocr"))
                and self.meta["method"] == f"mix{cfg['mix']}"
            ):
                self.reranker = _LazyEdge()
                self.depth = cfg["top_k"]
                self.alpha = cfg["alpha"]
        self.encoder = load_encoder(self.meta["model"])
        self.encoder.encode(["прогрев"], True)
        self.visual = {}
        self.related = self.vec.get("desc")
        for mode, name in (("vision", "qv"), ("mistral", "mistral")):
            if scope == "full" and mode == "vision":
                continue
            folder = Path("artifacts/embeddings") / mode / scope
            if not (folder / "meta.json").exists():
                continue
            if only_bge and (
                mode == "vision"
                or not (folder / "vectors.npy").is_file()
                or not (folder / "ids.json").is_file()
            ):
                continue
            meta = json.loads((folder / "meta.json").read_text())
            ids, mat = self._vectors(folder, name)
            expected = self.catalogue.items if self.final is not None else self.records
            if (
                len(ids) != len(expected)
                or set(ids) != expected.keys()
                or len(ids) != len(mat)
            ):
                raise ValueError("Incomplete visual channel")
            # Existing vectors are sufficient for neighbours even on a CPU-only
            # server that cannot encode new visual queries.
            self.related = (ids, mat)
            if not only_bge:
                self.visual[mode] = (name, ids, mat, meta)
        if self.related is not None:
            self.related_index = {key: i for i, key in enumerate(self.related[0])}
        self.personalizer = personal_api.index(self)
        self.hybrid = None
        self.chopper = None
        self.fusion_precision = None
        profile = Path("experiments/fusion_frozen.json")
        if profile.exists() and "desc" in self.vec and "mistral" in self.visual:
            self.load_fusion(json.loads(profile.read_text()))
        if self.chopper is not None:
            from src.rerank import FOLDER

            if not all(
                (FOLDER / name).is_file()
                for name in ("tokenizer.json", "onnx/model_quantized.onnx")
            ):
                self.reranker = None
        elif self.reranker is not None:
            self.reranker.score(
                "прогрев", self.vec["auto"][0][: self.depth], self.records
            )

    def _vectors(self, folder, model, *, partial=False):
        ids = json.loads((folder / "ids.json").read_text())
        matrix = np.load(folder / "vectors.npy", mmap_mode="r")
        if self.final is not None:
            return self.final.channel(ids, matrix, model, partial=partial)
        return ids, matrix

    def load_fusion(self, profile):
        from src.fusion import HybridIndex, required

        if not all(self.meta[k] == v for k, v in profile["backbone"].items()):
            raise ValueError("Selected hybrid profile needs the matching Giga index")
        _, keys, matrix, visual = self.visual["mistral"]
        if visual["method"] != profile["visual"]:
            raise ValueError("Selected visual index mismatch")
        channels = {
            "nf_ocr": self.vec["ocr"],
            "nf_desc": self.vec["desc"],
            "image": (keys, matrix),
        }
        for field in required(profile["pool"], profile["rank"]) - channels.keys():
            if field not in ("nf_caption", "nf_meaning"):
                raise ValueError("Unsupported channel " + field)
            path = Path(self.meta["vectors"]) / field[3:]
            # External captions and meanings share the description embedding.
            channels[field] = self._vectors(
                path, self.meta["model"] + "_desc", partial=True
            )
        keys = self.vec["desc"][0]
        backend = os.getenv("MEMDEX_FUSION_RERANKER", "auto")
        if backend not in ("auto", "edge", "chopper"):
            raise ValueError("Expected MEMDEX_FUSION_RERANKER=auto, edge or chopper")
        compatible = (profile["depth"], profile["alpha"], profile["keep_first"]) == (
            20, 0.25, True
        )
        if backend == "chopper" and not compatible:
            raise ValueError("Chopper requires the validated top-20 profile")
        use_chopper = backend == "chopper" or (
            backend == "auto" and self.meta["scope"] == "full"
            and not self.cpu and compatible
        )
        if not use_chopper and self.reranker is None:
            return
        index = HybridIndex
        if use_chopper:
            from experiments.stand_ranker import StandHybrid

            index = StandHybrid
        self.hybrid = index(profile, keys, channels)
        # Reserve the two query encoders first. The reranker is optional.
        self.encode_query("прогрев", "mistral")
        self.fusion_precision = "int8"
        if use_chopper:
            self.chopper = self._load_chopper(
                keys, required=backend == "chopper" or self.reranker is None
            )
            if self.chopper is None:
                self.hybrid = HybridIndex(profile, keys, channels)

    def _load_chopper(self, keys, *, required):
        import torch

        from experiments.stand_ranker import make_chopper

        try:
            model = make_chopper("cpu" if self.cpu else "cuda")
            self.hybrid.rerank(
                "прогрев", keys[:20], np.zeros(20, np.float32), model, self.records
            )
        except (FileNotFoundError, ModuleNotFoundError, torch.cuda.OutOfMemoryError):
            if required:
                raise
            logging.getLogger(__name__).warning(
                "Chopper unavailable, keeping Edge for hybrid search", exc_info=True
            )
            return None
        self.fusion_precision = {
            torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"
        }[model.engine.encoder.dtype]
        return model

    def search_fusion(self, q, rerank, allowed=None, shortlist=None):
        from src.vision import unit

        if self.hybrid is None:
            raise HTTPException(400, "Гибридный поиск недоступен")
        with self.lock:
            vec = self.encode_query(q)
            image = unit(
                self.encode_query(q, "mistral"), self.visual["mistral"][3]["dimension"]
            )
            ids, scores = self.hybrid.retrieve(vec, image, allowed=allowed)
            if shortlist is not None:
                shortlist.set_result(tuple(ids))
            if rerank:
                # The explicit rerank mode and historical replays retain Edge.
                model = getattr(self, "chopper", None) or self.reranker
                try:
                    ids = self.hybrid.rerank(q, ids, scores, model, self.records)
                except RuntimeError as exc:
                    import torch

                    if shortlist is None or not isinstance(exc, torch.cuda.OutOfMemoryError):
                        raise
                    raise RerankUnavailable from exc
            return ids

    def load_unconstrained(self, profile):
        """Reuse only dev document matrices and the matching VLM outputs for the demo."""
        from src.profiles import source

        vlm, mix, *_ = profile["method"].split(":")
        if (
            profile["model"] != self.meta["model"]
            or not mix.startswith("mix")
            or source(vlm) != self.meta["ocr"]
        ):
            return
        folder = Path("artifacts/embeddings") / profile["model"]
        captions = Path("results/vlm") / f"{vlm}.parquet"
        channels = [folder / source(vlm), folder / vlm]
        if not captions.exists() or not all(
            (p / f).is_file() for p in channels for f in ("ids.json", "vectors.npy")
        ):
            return
        fields = ["id", "caption", "meaning", "tags", "use_cases"]
        records = {
            r["id"]: r for r in pq.read_table(captions, columns=fields).to_pylist()
        }
        matrices = [
            (
                json.loads((p / "ids.json").read_text()),
                np.load(p / "vectors.npy", mmap_mode="r"),
            )
            for p in channels
        ]
        assert records.keys() == self.records.keys()
        for ids, mat in matrices:
            assert len(ids) == len(set(ids)) == len(mat) and set(ids) <= records.keys()
            assert mat.shape[1] == self.vec["auto"][1].shape[1]
        self.vec["quality"] = join_matrix(*matrices, int(mix[3:]) / 100)
        self.quality_records = records

    def encode_query(self, text, name=None):
        # A cold switch frees the previous model before creating another one.
        name = name or self.meta["model"]
        with self.lock:
            if name == "mistral" and self.hybrid is not None:
                if self.image_query is None:
                    from src.mistral_query import MistralQueryEncoder

                    if self.encoder is not None and self.encoder.name == "qv":
                        self.close()
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    self.image_query = MistralQueryEncoder()
                return self.image_query.encode([normalize(text)], True)[0]
            if self.encoder is None or self.encoder.name != name:
                import gc

                import torch

                self.close()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.encoder = load_encoder(name)
            return self.encoder.encode([normalize(text)], True)[0]

    def close(self):
        self.image_query = None
        if hasattr(self.encoder, "close"):
            self.encoder.close()
        self.encoder = None

    def _eligible(self, emotion):
        if emotion is None:
            return self.catalogue.items
        group = self.catalogue.groups.get(("emotion", emotion), ())
        return self.catalogue.items.keys() & group

    def similar(self, key, k, emotion=None):
        key = self.catalogue.aliases.get(key, key)
        if key not in self.catalogue.items:
            raise HTTPException(404, "Мем не найден")
        if self.related is None or key not in self.related_index:
            raise HTTPException(400, "Нет данных для поиска похожих мемов")
        allowed = self._eligible(emotion)
        if not allowed:
            return []
        ids, matrix = self.related
        scores = matrix @ matrix[self.related_index[key]]
        # Restrict to public representatives. Discard both the source card
        # and all retired aliases even if they rank ahead of a visible item.
        eligible = (
            ids[i]
            for i in np.argsort(-scores, kind="stable")
            if ids[i] != key and ids[i] in allowed
        )
        return list(islice(eligible, k))

    def search(self, q, mode, k, emotion=None):
        # Always filter server-side, including legacy search modes. Overfetch
        # candidates so that a withheld result need not leave an empty slot.
        if emotion is not None:
            allowed = self._eligible(emotion)
            if not allowed:
                return []
            ids = self._rank(q, mode, k, allowed=allowed)
        else:
            ids = self._rank(q, mode, min(100, k + 32))
        return self.catalogue.unique(ids)[:k]

    def _rank(self, q, mode, k, *, allowed=None):
        def lexical(limit):
            index = self.lex["ocr"]
            n = len(index.ids) if allowed is not None else limit
            return _take(index.search(q, n), allowed, limit)

        def nearest(ids, matrix, vec, limit):
            n = len(ids) if allowed is not None else limit
            return _take(dense(ids, matrix, vec, n), allowed, limit)

        if mode == "candidates" or (mode == "auto" and self.hybrid is not None):
            return self.search_fusion(q, mode == "auto", allowed)[:k]
        if mode == "base":
            mode = "auto"
        if mode == "bm25":
            return lexical(k)
        if mode in ("vision", "mistral"):
            if mode not in self.visual:
                raise HTTPException(400, "Визуальный индекс не загружен")
            name, ids, mat, meta = self.visual[mode]
            from src.vision import unit

            return nearest(
                ids, mat, unit(self.encode_query(q, name), meta["dimension"]), k
            )
        vec = self.encode_query(q)
        if mode == "rrf":
            return rrf([lexical(40), nearest(*self.vec["ocr"], vec, 40)], k=k)
        if mode == "rerank":
            if self.reranker is None:
                raise HTTPException(400, "Реранкер недоступен")
            ids, mat = self.vec["auto"]
            scores = mat @ vec
            order = np.argsort(-scores, kind="stable")
            if allowed is not None:
                order = [i for i in order if ids[i] in allowed]
                if not order:
                    return []
            order = order[: max(k, self.depth)]
            first = order[: self.depth]
            with self.lock:
                reranked = self.reranker.rerank(
                    q, [ids[i] for i in first], scores[first], self.records, self.alpha
                )
            return (reranked + [ids[i] for i in order[self.depth :]])[:k]
        if mode not in self.vec:
            raise HTTPException(400, "Канал недоступен")
        return nearest(*self.vec[mode], vec, k)

    def details(self, id, mode="auto"):
        id = self.catalogue.aliases.get(id, id)
        if id not in self.catalogue.items:
            raise HTTPException(404, "Мем не найден")
        item = {k: v for k, v in self.records[id].items() if k != "image_path"}
        if mode == "quality":
            item.update(self.quality_records[id])
        facets = self.catalogue.items[id]
        if facets is not None:
            # Raw VLM keywords stay in the retrieval documents.
            item["tags"] = (
                list(
                    dict.fromkeys(
                        s for field in PUBLIC_KINDS for s in facets.get(field) or []
                    )
                )
                or None
            )
        index = getattr(self, "image_index", None)
        if index is not None and id in index.sizes:
            width, height = index.sizes[id]
            item.update(thumbnail="/thumbnail/" + id, width=width, height=height)
        else:
            item.update(previews.metadata(self, id))
        return dict(image="/image/" + id, facets=facets, **item)

    def prepare_search(self):
        """Prepare immutable public card JSON once per catalogue snapshot."""
        self.image_index = ImageIndex.load(self, self.meta["scope"])
        self.image_slots = anyio.CapacityLimiter(6)
        self.search_slots = anyio.CapacityLimiter(6)
        if self.image_index is not None:
            self.cards = {}
            self.grid = {}
            for key in self.catalogue.items:
                card = self.details(key)
                self.cards[key] = encode_card(card)
                # The browser fetches fresh details on opening a card. Omit
                # duplicate URLs and full text from the paginated results.
                self.grid[key] = encode_card(
                    {
                        "id": key,
                        "facets": card["facets"],
                        "width": card["width"],
                        "height": card["height"],
                        "caption": card.get("caption") or card.get("ocr_raw"),
                    }
                )
        self.adaptive = AdaptiveSearch(
            self,
            int(os.getenv("MEMDEX_MODEL_BUDGET_MS", "680" if self.hybrid else "450")),
        )


def encode_card(item):
    return json.dumps(
        item, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def accepts_gzip(request):
    for entry in request.headers.get("accept-encoding", "").lower().split(","):
        coding, _, params = entry.strip().partition(";")
        if coding.strip() == "gzip":
            return not params or params.strip() in {"q=1", "q=1.0"}
    return False


def result_response(
    engine, ids, ms, mode="auto", fallback=False, grid=False, compress=False, progress=None,
    personalization=None,
):
    meta = {"ms": ms, "fallback": fallback}
    if progress is not None:
        meta["achievements"] = progress
    if personalization is not None:
        meta["personalization"] = personalization
    cards = getattr(engine, "grid" if grid else "cards", None)
    if cards is None or mode == "quality":
        return {**meta, "items": [engine.details(i, mode) for i in ids]}
    # Only trusted JSON fragments generated by json.dumps above are spliced.
    prefix = encode_card(meta)[:-1]
    body = (
        prefix
        + b',"items":['
        + b",".join(cards[i] for i in ids if i in engine.catalogue.items)
        + b"]}"
    )
    headers = {"Cache-Control": "no-store", "Vary": "Accept-Encoding"}
    if personalization is not None:
        headers.update(accounts.PRIVATE)
    if compress and len(body) >= 1024:
        body = gzip.compress(body, compresslevel=1)
        headers["Content-Encoding"] = "gzip"
    return Response(body, media_type="application/json", headers=headers)


def search_progress(request, started_at, action, *args):
    # Only explicit interactions in the signed-in UI can affect progress.
    # Anonymous requests and history navigation never touch the account DB.
    if request is None or "x-memdex-user" not in request.headers:
        return None
    try:
        uid = accounts.require_user(request)
        store = request.app.state.achievements
        getattr(store, action)(uid, *args, started_at=started_at)
        return store.list(uid)
    except HTTPException:
        # A stale tab may still search public images, without any account data.
        return None
    except sqlite3.Error:
        logging.getLogger(__name__).exception("Could not save search progress")
        return None


def editor_engine():
    name = os.getenv("MEMDEX_EDITOR", "vpysano").lower()
    if name == "vpysano":
        return Vpysano()
    if name == "lama":
        from src.lama import Lama

        model = Lama()
        if socket_path := os.getenv("MEMDEX_LAMA_SOCKET"):
            from src.lama_bridge import connect

            return connect(socket_path, model)
        if model.configured:
            _ = model.session  # Load all workers before accepting requests.
        return model
    raise ValueError("MEMDEX_EDITOR must be vpysano or lama")


@asynccontextmanager
async def startup(app):
    app.state.accounts = accounts.Accounts()
    app.state.personal_study = personal_study.Store(
        app.state.accounts.path.with_name("personal-study.sqlite3")
    )
    editor = editor_engine()
    app.state.search_log = SearchLog()
    app.state.search = Search(os.getenv("MEMDEX_SCOPE", "validation"))
    app.state.achievements = achievements.Achievements(
        app.state.accounts, catalogue=app.state.search.catalogue
    )
    app.state.edits = EditQueue(editor, achievements=app.state.achievements)
    renderer = flux_bridge.configured()
    app.state.generation = generation.Generation(
        app.state.accounts, app.state.achievements, renderer
    )
    try:
        app.state.search.prepare_search()
        # Keep the original approved index intact for reversible moderation.
        engine = app.state.search
        engine.visibility = Visibility(engine, app.state.achievements)
        engine.visibility.publish(catalogue_admin.hidden(app.state.accounts, engine.meta["scope"]))
        yield
    finally:
        app.state.generation.close()
        if renderer is not None:
            renderer.close()
        if hasattr(app.state.search, "adaptive"):
            app.state.search.adaptive.close()
        app.state.edits.close()
        if hasattr(editor, "close"):
            editor.close()
        app.state.search.close()
        app.state.search_log.close()
        del app.state.search_log


app = FastAPI(title="Memdex", lifespan=startup)
app.include_router(accounts.router)
app.include_router(catalogue_admin.router)
app.include_router(personal_study.router)
app.include_router(achievements.router)
app.include_router(generation.router)
app.include_router(editor_router)
app.mount("/ui", StaticFiles(directory="web/ui"), name="ui")


@app.post("/api/edits/{key}/saved")
def saved_edit(key: str, request: Request, response: Response):
    uid = accounts.require_user(request)
    app.state.edits.saved(key, uid)
    response.headers.update(accounts.PRIVATE)
    return {"achievements": app.state.achievements.list(uid)}


@app.get("/")
def home():
    return FileResponse(
        "web/index.html",
        headers={"Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"},
    )


@app.get("/generate")
def generator_page():
    return FileResponse(
        "web/generate.html",
        headers={"Referrer-Policy": "no-referrer", "Cache-Control": "private, no-store"},
    )


@app.get("/api/info")
def info(response: Response):
    response.headers["Cache-Control"] = "private, no-store"
    engine = app.state.search
    meta = engine.meta
    release = getattr(engine, "final", None)
    choices = ["y35", "f350", "y40", "y58", "y31", "f305", "f444", "y95"]
    if meta["scope"] == "full":
        showcase = Path("experiments/showcase.json")
        choices = json.loads(showcase.read_text()) if showcase.exists() else []
    ids = engine.catalogue.unique(choices)
    if len(ids) < len(choices):
        ids.extend(
            key
            for key in list(engine.catalogue.items)[: len(choices)]
            if key not in ids
        )
        ids = ids[: len(choices)]
    return {
        "count": len(engine.catalogue.items),
        "final_counts": release.counts if release else None,
        "base_excluded_count": len(release.excluded) if release else 0,
        "unique_count": getattr(engine, "unique_count", None),
        "watermark_count": getattr(engine, "watermark_count", 0),
        "screened": getattr(engine, "cleared", None) is not None,
        "tag_options": engine.catalogue.options(),
        "benchmark_available": BENCHMARK.is_file(),
        "scope": meta["scope"],
        "device": "cpu" if engine.cpu else "cuda",
        "model": meta["model"],
        "fusion": engine.hybrid is not None,
        "fusion_depth": engine.hybrid.spec["depth"] if engine.hybrid else None,
        "fusion_reranker": (
            "chopper" if getattr(engine, "chopper", None) is not None
            else "edge" if engine.hybrid else None
        ),
        "fusion_precision": getattr(engine, "fusion_precision", None),
        "results_default": 4,
        "quality": "quality" in engine.vec,
        "rerank": engine.reranker is not None,
        "vision": "vision" in engine.visual,
        "mistral": "mistral" in engine.visual,
        "image_upload": getattr(engine, "image_index", None) is not None,
        "similar": getattr(engine, "related", None) is not None,
        "personalization": getattr(engine, "personalizer", None) is not None,
        "visual_profiles": {k: v[3]["method"] for k, v in engine.visual.items()},
        "examples": [engine.details(id) for id in ids],
    }


@app.get("/api/progress")
def progress():
    """Only publish counts derived from completed checkpoints."""
    engine = app.state.search
    meta = engine.meta
    if getattr(engine, "final", None) is not None:
        return {"stage": "ready", "total": len(engine.catalogue.items)}
    status = Path("data/full/memes.json")
    if not status.exists():
        return {"stage": "validation"}
    total = json.loads(status.read_text())["status"]["kept"]
    if meta["scope"] == "full":
        return {"stage": "ready", "total": total}
    config = Path("experiments/frozen.json")
    if not config.exists():
        return {"stage": "validation"}
    name = json.loads(config.read_text())["production"]["vlm"]
    source = Path("results/full/vlm") / (name + ".stats.json")
    if not source.exists():
        return {"stage": "validation"}
    stats = json.loads(source.read_text())
    stage = "descriptions"
    if stats["n"] == total:
        stage = "text"
        if Path("artifacts/indexes/full/audit.json").exists():
            stage = "vision"
        if Path("artifacts/embeddings/mistral/full/meta.json").exists():
            stage = "verification"
    return {"stage": stage, "total": total, "done": stats["ok"]}


@app.get("/api/search")
async def search(
    request: Request,
    response: Response,
    grid: bool = False,
    q: str = Query(min_length=1, max_length=512),
    mode: Literal[
        "auto",
        "base",
        "candidates",
        "bm25",
        "ocr",
        "desc",
        "rrf",
        "rerank",
        "vision",
        "mistral",
        "quality",
    ] = "auto",
    k: int = Query(default=4, ge=1, le=100),
    origin: Literal["typed", "example", "switch", "navigation", "retry", "api"] = "api",
    emotion: str | None = Query(default=None, min_length=1, max_length=128),
):
    if not normalize(q):
        raise HTTPException(422, "Введите запрос")
    engine = app.state.search
    response.headers["Cache-Control"] = "no-store"
    return await anyio.to_thread.run_sync(
        run_search,
        engine,
        q,
        mode,
        k,
        origin,
        emotion,
        time.perf_counter(),
        grid,
        accepts_gzip(request),
        request if origin == "typed" else None,
        time.time(),
        limiter=getattr(engine, "search_slots", None),
    )


def rank_query(engine, q, mode, k, emotion, arrived):
    if mode == "quality" and "quality" not in engine.vec:
        raise HTTPException(
            400, "Поиск с Qwen3.5-2B доступен только на валидационной сотне."
        )
    if hasattr(engine, "adaptive"):
        return engine.adaptive.search(q, mode, k, emotion, arrived)
    if emotion is None:
        return engine.search(q, mode, k), False
    return engine.search(q, mode, k, emotion=emotion), False


def run_search(engine, q, mode, k, origin, emotion, arrived, grid, compress,
               request=None, started_at=None):
    log = getattr(app.state, "search_log", None)
    if log is not None:
        row = log.begin(q, mode, origin, engine.meta["scope"], k)
    start = time.perf_counter()
    completed = None
    try:
        ids, fallback = rank_query(engine, q, mode, k, emotion, arrived)
        ms = round((time.perf_counter() - start) * 1000, 2)
        progress = search_progress(request, started_at, "search", q, ids)
        result = result_response(engine, ids, ms, mode, fallback, grid, compress, progress)
        completed = ids
        return result
    finally:
        if log is not None:
            log.finish(row, completed, round((time.perf_counter() - start) * 1000, 2))


@app.post("/api/personalize")
@app.post("/api/personalize/compare")
async def personalize(request: Request, response: Response):
    response.headers.update(accounts.PRIVATE)
    arrived, started_at = time.perf_counter(), time.time()
    options = await personal_api.parse(request)
    engine = request.app.state.search
    compare = request.url.path.endswith("/compare")
    compress = accepts_gzip(request)

    def lookup():
        control, ids, fallback, meta = personal_api.rank(
            request, options, compare, arrived, rank_query
        )
        ms = round((time.perf_counter() - arrived) * 1000, 2)
        mode = "auto" if options.kind == "feed" else options.mode
        if compare:
            return {
                "ms": ms, "fallback": fallback, "personalization": meta,
                "control": personal_api.cards(engine, control, mode, options.grid),
                "variant": personal_api.cards(engine, ids, mode, options.grid),
            }
        progress = None
        if options.origin == "typed" and options.kind != "feed":
            progress = search_progress(request, started_at, "search", options.q, ids)
        return result_response(
            engine, ids, ms, mode, fallback, options.grid, compress, progress, meta
        )

    return await anyio.to_thread.run_sync(
        lookup, limiter=getattr(engine, "search_slots", None)
    )


@app.post("/api/search/image")
async def search_image(
    request: Request,
    response: Response,
    grid: bool = False,
    k: int = Query(default=4, ge=1, le=100),
    emotion: str | None = Query(default=None, min_length=1, max_length=128),
):
    """Accept an image body only. Never write uploads to disk or the query log."""
    started_at = time.time()
    engine = app.state.search
    index = getattr(engine, "image_index", None)
    if index is None:
        raise HTTPException(503, "Индекс изображений недоступен")
    if request.headers.get("content-type", "").split(";")[0].lower() not in {
        "image/jpeg",
        "image/png",
        "image/webp",
    }:
        raise HTTPException(415, "Выберите JPEG, PNG или WebP")
    start = time.perf_counter()
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Изображение больше 5 МиБ")
        data.extend(chunk)
    compress = accepts_gzip(request)

    def lookup():
        try:
            ids = index.search(data, k, engine._eligible(emotion))
        except ValueError:
            raise HTTPException(422, "Не удалось прочитать изображение") from None
        ms = round((time.perf_counter() - start) * 1000, 2)
        progress = search_progress(request, started_at, "image_search", ids)
        return result_response(engine, ids, ms, grid=grid, compress=compress, progress=progress)

    response.headers["Cache-Control"] = "no-store"
    return await anyio.to_thread.run_sync(lookup, limiter=engine.image_slots)


@app.get("/api/similar")
def similar(
    request: Request,
    response: Response,
    grid: bool = False,
    id: str = Query(min_length=1, max_length=128),
    k: int = Query(default=12, ge=1, le=100),
    emotion: str | None = Query(default=None, min_length=1, max_length=128),
):
    """Find public neighbours locally. Viewing a card is not a text query."""
    started_at = time.time()
    response.headers["Cache-Control"] = "private, no-store"
    engine = app.state.search
    start = time.perf_counter()
    ids = engine.similar(id, k, emotion)
    ms = round((time.perf_counter() - start) * 1000, 2)
    progress = search_progress(request, started_at, "similar", id, ids)
    return result_response(engine, ids, ms, grid=grid, compress=accepts_gzip(request), progress=progress)


@app.get("/api/tag")
def browse_tag(
    response: Response,
    kind: Literal["audience", "templates", "mood", "topics", "emotion", "format"],
    value: str = Query(min_length=1, max_length=128),
    page: int = Query(default=1, ge=1),
    emotion: str | None = Query(default=None, min_length=1, max_length=128),
):
    """Browse a public tag without creating a text-search log entry."""
    response.headers["Cache-Control"] = "private, no-store"
    engine = app.state.search
    ids, total = engine.catalogue.page(kind, value, page, 12, emotion)
    return {
        "items": [engine.details(key) for key in ids],
        "total": total,
        "page": page,
        "page_size": 12,
    }


@app.get("/api/meme/{id}")
def meme(id: str, response: Response):
    """Look up a saved image in the active index without sending a search query."""
    response.headers["Cache-Control"] = "private, no-store"
    return app.state.search.details(id)


def _image_response(key, width=None):
    try:
        data, mime = previews.read(app.state.search, key, width)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
        raise HTTPException(404) from None
    return Response(
        data,
        media_type=mime,
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/image/{id}")
def image(id: str):
    return _image_response(id)


@app.get("/thumbnail/{id}")
def thumbnail(id: str, width: int = previews.WIDTHS[0]):
    if width not in previews.WIDTHS:
        raise HTTPException(422, "Неизвестный размер миниатюры")
    return _image_response(id, width)


@app.get("/experiments")
def dashboard():
    return FileResponse("web/experiments.html")


def result_path(split, name):
    if split == "test" and not Path("experiments/frozen.json").exists():
        raise HTTPException(404, "Оценка test закрыта")
    path = Path("results") / split / name
    if not path.exists():
        raise HTTPException(404, "Расчёт ещё не завершён")
    return path


@app.get("/api/experiments")
def comparisons(split: Literal["dev", "test"] = "dev"):
    import csv

    from src.profiles import source

    config = Path("experiments/frozen.json")
    chosen = json.loads(config.read_text())["production"] if config.exists() else {}
    output = []
    with result_path(split, "procedures.csv").open() as f:
        for record in csv.DictReader(f):
            model = record.pop("model")
            method = record.pop("method")
            variant, mode, *_ = method.split(":")
            vision = not variant.startswith(("easy_", "v5_", "v6_"))
            includes_ocr = mode in ("hybrid", "all") or mode.startswith("mix")
            ocr = (
                (
                    source(variant)
                    if includes_ocr or "_ocr" in variant or "balanced" in variant
                    else None
                )
                if vision
                else variant
            )
            selected = (
                model == chosen.get("model")
                and method == f"{chosen.get('vlm')}:{chosen.get('method')}:dense"
            )
            output.append(
                dict(
                    model=model,
                    method=method,
                    mode=mode,
                    ocr=ocr,
                    vlm=variant if vision else None,
                    selected=selected,
                    **{k: float(v) for k, v in record.items()},
                )
            )
    for folder, title in (("vision", "Qwen3-VL"), ("mistral", "Mistral")):
        visual = (Path("results") / folder) / (split + ".csv")
        lock = Path("experiments") / (folder + "_frozen.json")
        if visual.exists():
            winner = json.loads(lock.read_text())["method"] if lock.exists() else None
            with visual.open() as f:
                for rec in csv.DictReader(f):
                    mode = rec.pop("mode")
                    method = rec.pop("method")
                    label = f"{title} · {rec.pop('side')} · {rec.pop('dimension')}D"
                    encoder = rec.pop("model")
                    output.append(
                        dict(
                            model=encoder,
                            method=method,
                            mode="visual_" + mode,
                            vlm=label,
                            ocr=source("x_cyr_small") if mode != "image" else None,
                            selected=winner == method,
                            **{k: float(v) for k, v in rec.items()},
                        )
                    )
    # Keep frozen experimental profiles distinguishable from the best dev results.
    points = (
        leaders(dev_rows()) if Path("results/dev/all_procedures.csv").is_file() else {}
    )
    roles = {(x["model"], x["method"]): role for role, x in points.items()}
    for row in output:
        row["frozen"] = row["selected"]
        row["leader"] = roles.get((row["model"], row["method"]))
        row["selected"] = row["leader"] is not None
    engine = app.state.search
    fusion_file = Path("results/fusion5000") / split / "metrics.json"
    return {
        "rows": output,
        "fusion5000": json.loads(fusion_file.read_text())
        if fusion_file.exists()
        else None,
        "available": {
            "quality": "quality" in engine.vec,
            "budget": engine.meta["model"] == "nf4",
            "image": "mistral" in engine.visual,
        },
        "test": Path("results/test/intervals.csv").is_file(),
        "full_report": (
            MODELS_REPORT.is_file()
            if getattr(engine, "cleared", None) is not None
            else any(
                Path("results", filename).is_file()
                for filename in ("Memdex.pdf", "Memdex-validation.pdf")
            )
        ),
    }


@app.get("/api/experiments.csv")
def experiments_csv(split: Literal["dev", "test"] = "dev"):
    combined = Path("results") / split / "all_procedures.csv"
    return FileResponse(
        combined if combined.exists() else result_path(split, "procedures.csv"),
        filename=f"Memdex-{split}.csv",
        media_type="text/csv",
    )


BENCHMARK = Path("results/validation5000/run/Memdex-5000.pdf")
MODELS_REPORT = Path("results/Memdex-models.pdf")


@app.get("/benchmark.pdf")
def benchmark_pdf():
    if not BENCHMARK.is_file():
        raise HTTPException(404)
    return FileResponse(
        BENCHMARK, media_type="application/pdf", headers={"Cache-Control": "no-cache"}
    )


@app.get("/report.pdf")
def pdf():
    if getattr(app.state.search, "cleared", None) is not None:
        # Older full reports embed image samples that cannot be filtered at request time.
        if not MODELS_REPORT.is_file():
            raise HTTPException(404)
        return FileResponse(MODELS_REPORT, media_type="application/pdf")
    path = Path("results/Memdex.pdf")
    if not path.is_file():
        path = path.with_name("Memdex-validation.pdf")
    if not path.is_file():
        path = path.with_name("Memdex-dev.pdf")
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="application/pdf")
