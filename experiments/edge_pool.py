"""Score a fixed shortlist with Edge INT8 on CPU, preserving candidate order.

Run from the project root. Input columns are query_id and ids. Output adds
scores and contains only the requested prefix. For nested prefix evaluations,
use a batch size dividing each prefix. Dynamic INT8 depends on batch peers.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from time import perf_counter

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq

from src.rerank import CHECKPOINT, FOLDER, LIMIT, REVISION, Reranker, document

CACHE = Path("results/hit100_5000/edge_cache")
FIELDS = ["id", "ocr_raw", "caption", "meaning", "use_cases", "tags"]


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_input(args):
    queries = {
        row["query_id"]: row["query_text"]
        for row in pq.read_table("data/queries.parquet", columns=["query_id", "query_text"],
                                 filters=[("split", "=", args.split)]).to_pylist()
    }
    rows = pq.read_table(args.input, columns=["query_id", "ids"]).to_pylist()
    if not rows or len(set(r["query_id"] for r in rows)) != len(rows):
        raise ValueError("Expected one nonempty shortlist per unique query_id")
    for row in rows:
        key, ids = row["query_id"], row["ids"]
        if key not in queries:
            raise ValueError(f"{key} is not a {args.split} query")
        if not isinstance(ids, list) or not args.depth <= len(ids) <= 100 or len(set(ids)) != len(ids):
            raise ValueError(f"{key} needs {args.depth} to 100 distinct ids")
        row["ids"] = ids[:args.depth]
    needed = {mid for r in rows for mid in r["ids"]}
    records = {}
    for scope in ("validation", "full"):
        meta = json.loads((Path("artifacts/indexes") / scope / "meta.json").read_text())
        for batch in pq.ParquetFile(meta["file"]).iter_batches(1024, columns=FIELDS):
            for r in batch.to_pylist():
                if r["id"] in needed:
                    if r["id"] in records:
                        raise ValueError(f"Duplicate document {r['id']}")
                    records[r["id"]] = r
    if missing := needed - records.keys():
        raise ValueError(f"Missing documents: {list(missing)[:3]}")
    return queries, records, rows


def save(path, rows, metadata):
    schema = pa.schema([("query_id", pa.string()), ("ids", pa.list_(pa.string())),
                        ("scores", pa.list_(pa.float32()))],
                       metadata={b"edge_pool": json.dumps(metadata).encode()})
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        pq.write_table(table, name, compression="zstd")
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def run(args):
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Use separate input and output files")
    if args.split == "test":
        if not args.frozen:
            raise ValueError("Test requires --frozen pointing to the chosen dev profile JSON")
        profile = json.loads(args.frozen.read_text())
        if not isinstance(profile, dict) or not profile:
            raise ValueError("Invalid frozen profile")
        if profile.get("batch_size", args.batch_size) != args.batch_size:
            raise ValueError("Frozen batch_size differs from --batch-size")
    queries, records, rows = load_input(args)
    config = dict(model=CHECKPOINT, revision=REVISION, limit=LIMIT, split=args.split,
                  ort=ort.__version__, batch_size=args.batch_size, threads=args.threads,
                  weights_sha256=file_hash(FOLDER / "onnx/model_quantized.onnx"),
                  tokenizer_sha256=file_hash(FOLDER / "tokenizer.json"))
    signature = fingerprint(config)
    docs = {mid: fingerprint(document(row)) for mid, row in records.items()}
    for row in rows:
        row["scores"] = [None] * args.depth

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.cache_dir / "edge.sqlite", timeout=60)
    # Scores are keyed by both the pair and its complete ordered batch.
    db.execute("""CREATE TABLE IF NOT EXISTS pairs (
        batch TEXT, pos INTEGER, query_id TEXT, meme_id TEXT, score REAL NOT NULL,
        PRIMARY KEY(batch, pos)) WITHOUT ROWID""")
    pending = []
    hits = 0
    for row in rows:
        qid = row["query_id"]
        for start in range(0, args.depth, args.batch_size):
            ids = row["ids"][start:start + args.batch_size]
            key = fingerprint([signature, qid, queries[qid], [(mid, docs[mid]) for mid in ids]])
            cached = db.execute("SELECT meme_id,score FROM pairs WHERE batch=? ORDER BY pos",
                                (key,)).fetchall()
            if [r[0] for r in cached] == ids:
                row["scores"][start:start + len(ids)] = [r[1] for r in cached]
                hits += len(ids)
            else:
                pending.append((key, row, start, ids))

    total = len(rows) * args.depth
    print(f"{args.split} {len(rows)} × {args.depth}, {hits}/{total} cached, "
          f"{args.workers} workers × {args.threads} threads, batch {args.batch_size}", flush=True)
    start_time = perf_counter()
    if pending:
        model = Reranker(threads=args.threads)

        def infer(job):
            _, row, _, ids = job
            return model.score(queries[row["query_id"]], ids, records).tolist()

        done = hits
        with ThreadPoolExecutor(args.workers) as pool:
            # Small windows bound queued work and keep cancellation responsive.
            for i in range(0, len(pending), 32):
                jobs = pending[i:i + 32]
                for job, scores in zip(jobs, pool.map(infer, jobs), strict=True):
                    key, row, start, ids = job
                    row["scores"][start:start + len(ids)] = scores
                    db.executemany("INSERT OR REPLACE INTO pairs VALUES(?,?,?,?,?)",
                                   [(key, j, row["query_id"], mid, scores[j]) for j, mid in enumerate(ids)])
                    done += len(scores)
                db.commit()
                speed = (done - hits) / (perf_counter() - start_time)
                print(f"{done}/{total}, {speed:.1f} new pairs/s, ETA {(total-done)/speed:.0f}s", flush=True)
    db.close()
    if any(not np.isfinite(np.asarray(row["scores"], dtype=float)).all() for row in rows):
        raise ValueError("Missing or non-finite score")
    config.update(depth=args.depth, workers=args.workers, cached=hits, total=total,
                  elapsed_s=perf_counter() - start_time, input_sha256=file_hash(args.input),
                  frozen_sha256=file_hash(args.frozen) if args.frozen else None)
    save(args.output, rows, config)
    print(f"Wrote {args.output} in {config['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cache-dir", type=Path, default=CACHE)
    p.add_argument("--frozen", type=Path)
    args = p.parse_args()
    if not 1 <= args.depth <= 100 or not 1 <= args.batch_size <= 100 or min(args.workers, args.threads) < 1:
        p.error("Both depth and batch size need 1..100, workers and threads must be positive")
    run(args)
