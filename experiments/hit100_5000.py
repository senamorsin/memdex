"""Measure the frozen pre-Edge scorer on the 100 labelled items plus 4900 Drive items."""

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.nf4 import REVISION, NF4Encoder
from src.normalize import normalize
from src.retrieval import join_matrix

OUT = Path("results/hit100_5000")
SEED = 42


def load(path):
    return json.loads(Path(path).read_text())


def encode(queries):
    key = hashlib.sha256(
        json.dumps([REVISION, queries], sort_keys=True).encode()
    ).hexdigest()
    filename = OUT / (key + ".npy")
    if not filename.exists():
        model = NF4Encoder()
        q = model.encode(
            [normalize(x["query_text"]) for x in queries], query=True, batch=1
        )
        np.save(filename, q)
    return np.load(filename)


def get_queries():
    OUT.mkdir(exist_ok=True, parents=True)
    queries = pq.read_table(
        "data/queries.parquet", filters=[("split", "=", "test")]
    ).to_pylist()
    assert len(queries) == len({x["query_id"] for x in queries}) == 160
    assert len({x["target_meme_id"] for x in queries}) == 40
    return queries


def matrix(scope, subset, cfg):
    meta = load(f"artifacts/indexes/{scope}/meta.json")
    assert all(meta[k] == cfg[k] for k in ("ocr", "vlm", "model"))
    assert meta["method"] == f"mix{cfg['mix']}"

    def read(field):
        root = Path(meta["vectors"]) / field
        keys = load(root / "ids.json")
        raw = np.load(root / "vectors.npy", mmap_mode="r")
        assert len(set(keys)) == len(keys) == len(raw)
        take = [i for i, k in enumerate(keys) if k in subset]
        vectors = raw[take]
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        return [keys[i] for i in take], vectors

    ids, values = join_matrix(read("ocr"), read("desc"), cfg["mix"] / 100)
    assert set(ids) == subset
    return ids, values


def sample():
    def manifest(file):
        return {
            r["id"]: r["sha256"]
            for r in pq.read_table(file, columns=["id", "sha256"]).to_pylist()
        }

    val = manifest("data/memes.parquet")
    full = manifest("data/full/memes.parquet")
    with open("experiments/drive_overlap.csv") as f:
        exclude = {r["drive_id"] for r in csv.DictReader(f)}
    assert len(exclude) == 3 and len(val) == 100
    chosen = set(random.Random(SEED).sample(sorted(set(full) - exclude), 4900))
    assert len(set(val.values()) | {full[k] for k in chosen}) == 5000
    return set(val), chosen


def evaluate():
    cfg = load("experiments/rerank_frozen.json")
    queries = get_queries()
    query_matrix = encode(queries)
    val, full = sample()
    base, a = matrix("validation", val, cfg)
    other, b = matrix("full", full, cfg)
    ids = base + other
    vectors = np.concatenate((a, b))
    assert vectors.shape == (5000, 2048) and len(set(ids)) == 5000
    gold = {q["query_id"]: set() for q in queries}
    for x in pq.read_table(
        "data/qrels.parquet", filters=[("relevance", ">", 0)]
    ).to_pylist():
        if x["query_id"] in gold:
            gold[x["query_id"]].add(x["meme_id"])
    method = f"{cfg['vlm']}:mix{cfg['mix']}:dense"
    previous = {
        r["query_id"]: r["ids"]
        for r in pq.read_table(
            "results/test/nf4/rankings.parquet",
            columns=["query_id", "ids"],
            filters=[("method", "=", method)],
        ).to_pylist()
    }
    assert len(previous) == len(queries)
    ranks = []
    for q, vec in zip(queries, query_matrix, strict=True):
        target = q["target_meme_id"]
        key = q["query_id"]
        assert target in gold[key] and gold[key] <= val
        scores = vectors @ vec
        order = np.argsort(-scores, kind="stable")
        top = [ids[i] for i in order[:100]]
        assert len(set(top)) == 100
        positions = np.empty_like(order)
        positions[order] = np.arange(1, len(ids) + 1)
        rank = int(positions[base.index(target)])
        best = min(int(positions[base.index(k)]) for k in gold[key])
        assert (rank <= 100) == (target in top)
        assert (best <= 100) == bool(gold[key].intersection(top))
        parity = [ids[i] for i in order if i < 100][:10] == previous[key]
        ranks.append(
            {
                "query_id": key,
                "query_type": q["query_type"],
                "target": target,
                "rank": rank,
                "first_known_rank": best,
                "target_hit": rank <= 100,
                "known_hit": best <= 100,
                "validation_parity": parity,
                "top100": top,
            }
        )
    summary = {
        "seed": SEED,
        "queries": len(ranks),
        "labelled": len(base),
        "unjudged": len(other),
        "model": cfg["model"],
        "method": method,
        "ocr": cfg["ocr"],
        "before_reranking": True,
    }
    for k in ("known_hit", "target_hit", "validation_parity"):
        summary[k] = sum(x[k] for x in ranks)
    for k in ("known_hit", "target_hit"):
        summary[k + "_at_100"] = summary[k] / len(ranks)
    print(summary)
    assert summary["validation_parity"] == 160
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "ids.json").write_text(json.dumps(ids, indent=2) + "\n")
    pq.write_table(pa.Table.from_pylist(ranks), OUT / "test.parquet")


if __name__ == "__main__":
    evaluate()
