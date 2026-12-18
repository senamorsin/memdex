"""Use the serving encoders for an isolated, frozen 5k replay with no search-log entries.

Optional LAN launcher. The one-time job reuses the already-loaded model pair,
takes the GPU lock for one query at a time and never installs a new HTTP route.
"""

import hashlib
import json
import random
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.fusion import HybridIndex
from src.vision import unit

DATA = Path("data/validation5000/final")
OUT = Path("results/validation5000/run")
PROFILE = Path("experiments/fusion_frozen.json")
BLOCK = 100


def fingerprint():
    digest = hashlib.sha256()
    for path in (
        PROFILE,
        DATA / "memes.parquet",
        DATA / "queries.parquet",
        Path("src/fusion.py"),
        Path("src/rerank.py"),
        Path("src/api.py"),
        Path("artifacts/indexes/full/meta.json"),
        Path("artifacts/embeddings/mistral/full/meta.json"),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    tmp.replace(path)


def subset(engine):
    source = engine.hybrid
    cfg = json.loads(PROFILE.read_text())
    assert source.spec == cfg and cfg["keep_first"] and cfg["depth"] == 20
    mask = set(pq.read_table(DATA / "memes.parquet", columns=["id"])["id"].to_pylist())
    ids = [key for key in source.ids if key in mask]
    assert len(ids) == len(mask) == 5000
    matrices = {}
    for name, (positions, matrix) in source.index.items():
        keep = [i for i, pos in enumerate(positions) if source.ids[pos] in mask]
        keys = [source.ids[positions[i]] for i in keep]
        matrices[name] = (keys, np.ascontiguousarray(matrix[keep]))
    return HybridIndex(cfg, ids, matrices)


def replay(engine, query, index, measure=False):
    with engine.lock:
        start = time.perf_counter()
        q = query["query_text"]
        vec = engine.encode_query(q)
        image = unit(
            engine.encode_query(q, "mistral"), engine.visual["mistral"][3]["dimension"]
        )
        encoded = time.perf_counter()
        ids, scores = index.retrieve(vec, image)
        retrieved = time.perf_counter()
        row = {
            "query_id": query["query_id"],
            "before": ids,
            "scores": scores.tolist(),
            "encode_ms": 1000 * (encoded - start),
            "retrieve_ms": 1000 * (retrieved - encoded),
        }
        if measure:
            ranked = index.rerank(q, ids, scores, engine.reranker, engine.records)
            reranked = time.perf_counter()
            items = [
                engine.details(mid)
                for mid in [v for v in ranked if v in engine.catalogue.items][:4]
            ]
            json.dumps({"items": items}, ensure_ascii=False, allow_nan=False)
            row.update(
                edge_ms=1000 * (reranked - retrieved),
                ready_ms=1000 * (time.perf_counter() - start),
                after=ranked,
            )
    return row


def generate(engine, log):
    signature = fingerprint()
    marker = OUT / "signature.txt"
    if marker.exists() and marker.read_text().strip() != signature:
        raise RuntimeError(
            "The fixed evaluation inputs changed; use a new run directory"
        )
    marker.write_text(signature + "\n")
    queries = pq.read_table(DATA / "queries.parquet").to_pylist()
    assert len(queries) == len({row["query_id"] for row in queries}) == 5000
    assert len({q["target_meme_id"] for q in queries}) == 5000
    index = subset(engine)
    (OUT / "profile.json").write_bytes(PROFILE.read_bytes())
    (OUT / "ids.json").write_text(json.dumps(index.ids))
    latency = OUT / "latency.parquet"
    if not latency.exists():
        log("Warmed single-query latency sample")
        sample = random.Random(420).sample(
            [q for q in queries if q["split"] == "dev"], 50
        )
        replay(engine, sample[0], index, True)
        timed = [replay(engine, q, index, True) for q in sample]
        save(latency, timed)
        log(f"Average ready_ms {np.mean([r['ready_ms'] for r in timed]):.1f}")
    # Start with the held-out fold for reporting. All weights were frozen previously.
    queries.sort(key=lambda q: q["split"] != "test")
    started = time.monotonic()
    blocks = []
    for offset in range(0, len(queries), BLOCK):
        path = OUT / f"pool-{offset:04d}.parquet"
        batch = queries[offset : offset + BLOCK]
        if path.exists():
            rows = pq.read_table(path).to_pylist()
            assert [r["query_id"] for r in rows] == [q["query_id"] for q in batch]
        else:
            rows = []
            for q in batch:
                rows.append(replay(engine, q, index))
                time.sleep(0.001)
            save(path, rows)
        blocks.append(pq.read_table(path))
        log(
            f"Retrieved {offset + len(batch)}/5000 in {time.monotonic() - started:.1f} s"
        )
    tmp = OUT / "before.tmp"
    pq.write_table(pa.concat_tables(blocks), tmp, compression="zstd")
    tmp.replace(OUT / "before.parquet")
    log("Retrieval complete")


def run_thread(engine):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "retrieve.log").open("a", buffering=1) as stream:
        try:
            generate(engine, lambda msg: print(time.strftime("%T"), msg, file=stream))
        except Exception:
            traceback.print_exc(file=stream)
            raise


def main():
    from experiments.lan import main as serve
    from src.api import app

    original = app.router.lifespan_context

    @asynccontextmanager
    async def with_replay(application):
        async with original(application) as state:
            thread = threading.Thread(
                target=run_thread, args=(application.state.search,), daemon=True
            )
            thread.start()
            yield state

    app.router.lifespan_context = with_replay
    serve()


if __name__ == "__main__":
    main()
