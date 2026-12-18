"""Warm full request replay. Shares the service lock and never touches visitor logs."""

import argparse
import gc
import json
import threading
import traceback
from contextlib import asynccontextmanager
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_live import DATA, OUT, save, subset
from src.fusion import refine
from src.rerank import document
from src.vision import unit


def load(name):
    if name == "bge":
        from experiments.validation5000_bge import BGE

        return BGE(
            batch=json.loads((OUT.parent / name / "config.json").read_text())["batch"]
        )
    if name == "jina":
        from experiments.validation5000_jina import Jina

        return Jina()
    if name == "chopper":
        from experiments.validation5000_chopper import Chopper

        return Chopper()
    if name not in ("edge", "none"):
        raise ValueError(name)
    return None


def measure(engine, index, inputs, name):
    with engine.lock:
        model = load(name)

    def one(row):
        q = row["query_text"]
        with engine.lock:
            tic = perf_counter()
            vec = engine.encode_query(q)
            image = unit(
                engine.encode_query(q, "mistral"),
                engine.visual["mistral"][3]["dimension"],
            )
            encoded = perf_counter()
            ids, scores = index.retrieve(vec, image)
            found = perf_counter()
            if name == "edge":
                ranked = index.rerank(q, ids, scores, engine.reranker, engine.records)
            elif name == "none":
                ranked = ids
            else:
                logits = model.score(q, [document(engine.records[k]) for k in ids[:20]])
                order = refine(scores, np.asarray(logits, np.float32), 20, 0.25, True)
                ranked = [ids[j] for j in order] + ids[20:]
            reranked = perf_counter()
            visible = [key for key in ranked if key in engine.catalogue.items]
            items = [engine.details(key) for key in visible]
            payload = json.dumps(
                {"ms": round((reranked - tic) * 1000, 2), "items": items},
                ensure_ascii=False,
                allow_nan=False,
            )
            done = perf_counter()
        return {
            "query_id": row["query_id"],
            "model": name,
            "before": ids,
            "after": ranked,
            "encode_ms": (encoded - tic) * 1000,
            "retrieve_ms": (found - encoded) * 1000,
            "rerank_ms": (reranked - found) * 1000,
            "finish_ms": (done - reranked) * 1000,
            "ready_ms": (done - tic) * 1000,
            "returned": len(visible),
            "chars": len(payload),
        }

    one(inputs[0])
    rows = [one(row) for row in inputs]
    save(OUT / ("timing-" + name + ".parquet"), rows)
    print(
        name, len(rows), "mean ms", np.mean([r["ready_ms"] for r in rows]), flush=True
    )


def run(engine, names):
    import torch

    index = subset(engine)
    dev = {
        r["query_id"]: r
        for r in pq.read_table(DATA / "queries.parquet").to_pylist()
        if r["split"] == "dev"
    }
    sample = pq.read_table(OUT / "latency.parquet")["query_id"].to_pylist()
    assert len(sample) == len(set(sample)) == 50
    for name in names:
        try:
            measure(engine, index, [dev[k] for k in sample], name)
        except Exception:
            traceback.print_exc()
            if __name__ != "__main__" or not LAN:
                raise
        finally:
            gc.collect()
            with engine.lock:
                torch.cuda.empty_cache()


def serve(names):
    from experiments.lan import main
    from src.api import app

    original = app.router.lifespan_context

    @asynccontextmanager
    async def with_timing(application):
        async with original(application) as state:
            thread = threading.Thread(
                target=run, args=(application.state.search, names), daemon=True
            )
            thread.start()
            yield state

    app.router.lifespan_context = with_timing
    main()


if __name__ == "__main__":
    import os

    from src.api import Search

    LAN = os.getenv("MEMDEX_TIMING_LAN") == "1"
    if LAN:
        serve(os.environ["MEMDEX_TIMING_MODELS"].split(","))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--models", nargs="+", default=["none", "edge", "bge", "chopper", "jina"]
        )
        args = parser.parse_args()
        engine = Search("full")
        try:
            run(engine, args.models)
        finally:
            engine.close()
