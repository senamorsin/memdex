"""Direct validation-only latency study, with a separate in-memory index and loopback HTTP.
Run one encoder per process. No writes to the original experiment or serving trees.
"""

from pathlib import Path
import csv
import json
import random
import socket
import sys
import threading
import time

import httpx
import numpy as np
import pyarrow.parquet as pq
import uvicorn
from fastapi import FastAPI, Query

from src.api import Search
from src.normalize import normalize
from src.profiles import source
from src.query_worker import load_encoder
from src.rerank import Reranker, load_vectors
from src.retrieval import Lexical, dense, doc, join_matrix, rrf
from src.vision import MISTRAL, QWEN, build, combined, inputs, unit

ROOT = Path("results/atlas/http")
DEV = Path("results/dev")
SEED = 18122026
N = 16


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def questions():
    qs = pq.read_table(
        "data/queries.parquet", filters=[("split", "=", "dev")]
    ).to_pylist()
    assert len(qs) == 240
    rng = random.Random(SEED)
    sample = []
    for kind in ["text", "visual", "meaning", "situation"]:
        block = [q for q in qs if q["query_type"].startswith(kind)]
        block.sort(key=lambda q: len(q["query_text"]))
        for part in np.array_split(block, N // 4):
            sample.append(rng.choice(part))
    rng.shuffle(sample)
    return sample


def method_key(r):
    if int(r.get("top_k", 0)):
        return (
            r["method"] + ":edge:" + str(int(r["top_k"])) + ":" + str(float(r["alpha"]))
        )
    return r["method"]


def profiles(model):
    configs = {
        r["method"]: r for r in rows(DEV / "all_procedures.csv") if r["model"] == model
    }
    if model in ("nf4", "bge"):
        folder = Path("results/rerank/winner" if model == "nf4" else "results/rerank")
        for r in rows(folder / "dev.csv"):
            if int(r["top_k"]):
                configs[method_key(r)] = r
    assert configs
    return configs


class Grid:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.encoder = None if model == "bm25s" else load_encoder(model)
        self.rerank = Reranker() if model in ("bge", "nf4") else None
        self.lex = {}
        self.vec = {}
        self.meta = {}
        self.plans = {}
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
            x["id"]: x
            for x in pq.read_table("data/memes.parquet", columns=fields).to_pylist()
        }
        assert len(self.records) == 100
        self.vis = {}
        for spec in (MISTRAL, QWEN):
            if model != spec.name:
                continue
            base = inputs()

            def get(kind, side):
                return build(
                    None,
                    base,
                    kind,
                    side,
                    spec.storage("validation"),
                    readonly=True,
                    spec=spec,
                )

            ocr = get("ocr", 0)
            for side in spec.sides:
                image = get("image", side)
                for mode in spec.modes:
                    matrix = get("joint", side) if mode == "joint" else image
                    for dim in spec.dimensions:
                        self.vis[spec.method(side, mode, dim)] = (
                            combined(matrix, ocr, mode, dim),
                            dim,
                        )

    def metadata(self, name):
        if name in self.meta:
            return self.meta[name]
        if name in self.vis:
            return self.records
        is_ocr = (Path("results/ocr") / (name + ".parquet")).exists()
        ocr = name if is_ocr else source(name)
        data = {k: dict(r) for k, r in self.records.items()}
        for r in pq.read_table(
            "results/ocr/" + ocr + ".parquet", columns=["id", "ocr_raw"]
        ).to_pylist():
            data[r["id"]].update(r)
        if not is_ocr:
            for r in pq.read_table(
                "results/vlm/" + name + ".parquet",
                columns=["id", "caption", "meaning", "tags", "use_cases"],
            ).to_pylist():
                data[r["id"]].update(r)
        self.meta[name] = data
        return data

    def lexical(self, name, mode):
        if (name, mode) not in self.lex:
            kind = (
                "ocr" if (Path("results/ocr") / (name + ".parquet")).exists() else "vlm"
            )
            data = pq.read_table(f"results/{kind}/{name}.parquet").to_pylist()
            items = [
                (x["id"], doc(x, "ocr" if kind == "ocr" else "desc")) for x in data
            ]
            self.lex[name, mode] = Lexical(items, mode)
        return self.lex[name, mode]

    def matrix(self, name):
        if name not in self.vec:
            self.vec[name] = load_vectors(self.model, name)
        return self.vec[name]

    def prepare(self, key, cfg):
        parts = cfg["method"].split(":")
        name = parts[0]
        meta = self.metadata(name)
        if key in self.vis:
            self.plans[key] = ("visual", self.vis[key], meta)
            return
        mode = parts[1]
        if mode in ("raw", "norm", "lemma"):
            self.plans[key] = ("lex", self.lexical(name, mode), meta)
        elif mode == "dense":
            self.plans[key] = ("dense", self.matrix(name), meta)
        elif mode.startswith("mix"):
            mat = join_matrix(
                self.matrix(source(name)), self.matrix(name), int(mode[3:]) / 100
            )
            if int(cfg.get("top_k", 0)):
                self.plans[key] = (
                    "edge",
                    (mat, int(cfg["top_k"]), float(cfg["alpha"])),
                    meta,
                )
            else:
                self.plans[key] = ("dense", mat, meta)
        else:
            assert mode in ("rrf", "hybrid", "all")
            base = name if mode == "rrf" else source(name)
            sources = [self.lexical(base, "lemma")]
            if mode == "all":
                sources.extend([self.matrix(base), self.lexical(name, "lemma")])
            sources.append(self.matrix(name))
            self.plans[key] = ("rrf", sources, meta)

    def search(self, q, key, k):
        mode, plan, docs = self.plans[key]
        if mode == "lex":
            return plan.search(q, k), docs
        with self.lock:
            vec = self.encoder.encode([normalize(q)], True)[0]
        if mode == "dense":
            ids = dense(*plan, vec, k)
        elif mode == "visual":
            mat, dim = plan
            ids = dense(*mat, unit(vec, dim), k)
        elif mode == "rrf":
            ids = rrf(
                [
                    s.search(q, 40) if isinstance(s, Lexical) else dense(*s, vec, 40)
                    for s in plan
                ],
                k=k,
            )
        elif mode == "edge":
            (keys, mat), depth, alpha = plan
            scores = mat @ vec
            order = np.argsort(-scores, kind="stable")[:depth]
            with self.lock:
                ids = self.rerank.rerank(
                    q, [keys[i] for i in order], scores[order], docs, alpha
                )[:k]
        return ids, docs


def bench(model):
    configs = profiles(model)
    ROOT.mkdir(exist_ok=True, parents=True)
    file = ROOT / (model + ".jsonl")
    done = (
        {x["key"] for x in map(json.loads, file.read_text().splitlines())}
        if file.exists()
        else set()
    )
    keys = [key for key in configs if key not in done]
    if not keys:
        return
    random.Random(SEED).shuffle(keys)
    qs = questions()
    grid = Grid(model)
    for key in keys:
        grid.prepare(key, configs[key])
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    class Payload:
        details = Search.details

    response = Payload()

    @app.get("/api/search")
    def search(
        q: str = Query(min_length=1, max_length=512),
        mode: str = "",
        k: int = Query(default=10, ge=1, le=40),
    ):
        assert normalize(q)
        start = time.perf_counter()
        ids, docs = grid.search(q, mode, k)
        response.records = docs
        return dict(
            ms=round((time.perf_counter() - start) * 1000, 3),
            items=[response.details(i) for i in ids],
        )

    with socket.socket() as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, access_log=False, log_level="error", lifespan="off")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("No server")
            time.sleep(0.02)
        try:
            with httpx.Client(
                base_url="http://127.0.0.1:" + str(port), trust_env=False, timeout=60
            ) as client:

                def query(key, q):
                    start = time.perf_counter_ns()
                    r = client.get(
                        "/api/search",
                        params={"q": q["query_text"], "mode": key, "k": 10},
                    )
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    d = r.raise_for_status().json()
                    ids = [x["id"] for x in d["items"]]
                    assert len(ids) == len(set(ids)) <= 10 and (
                        model == "bm25s" or len(ids) == 10
                    )
                    return dict(
                        qid=q["query_id"], http=elapsed, engine=d["ms"], ids=ids
                    )

                for key in dict.fromkeys(
                    [keys[0]] * 1 + [x for x in keys if ":edge:" in x][:1]
                ):
                    for _ in range(3):
                        query(key, {"query_text": "разогрев", "query_id": "warm"})
                # The same client and query sample for every method, with no memoized embeddings.
                with file.open("a") as out:
                    for i, key in enumerate(keys, 1):
                        sample = [query(key, q) for q in qs]
                        print(
                            json.dumps(dict(model=model, key=key, sample=sample)),
                            file=out,
                            flush=True,
                        )
                        if i == 1 or i % 10 == 0 or i == len(keys):
                            print(
                                model,
                                i,
                                len(keys),
                                key,
                                round(np.mean([x["http"] for x in sample]), 2),
                                flush=True,
                            )
        finally:
            server.should_exit = True
            thread.join(10)
            if hasattr(grid.encoder, "close"):
                grid.encoder.close()


if __name__ == "__main__":
    bench(sys.argv[1])
