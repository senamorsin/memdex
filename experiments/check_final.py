"""Detect omissions or source leakage before reporting a completed experiment."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load(file):
    return json.loads(Path(file).read_text())


def rows(file):
    return list(csv.DictReader(open(file)))


config = load("experiments/frozen.json")
visuals = {"vision": 24, "mistral": 3}
production = config["production"]
pqrs = pq.read_table("data/queries.parquet").to_pylist()
grades = {
    (r["query_id"], r["meme_id"]): r["relevance"]
    for r in pq.read_table("data/qrels.parquet").to_pylist()
}
assert len(pqrs) == len(set(r["query_text"] for r in pqrs)) == 400
assert len(grades) == 40000
assert all(grades[q["query_id"], q["target_meme_id"]] == 2 for q in pqrs)
assert all(n == 4 for n in Counter(q["target_meme_id"] for q in pqrs).values())
grids = {}
for split, n in [("dev", 240), ("test", 160)]:
    folder = Path("results") / split
    queries = {q["query_id"] for q in pqrs if q["split"] == split}
    assert len(queries) == n
    data = rows(folder / "comparison.csv")
    vis_rows = []
    vis_ranks = []
    for family, count in visuals.items():
        group = rows(f"results/{family}/{split}.csv")
        variants = {x["method"] for x in group}
        assert len(variants) == len(group) == count
        assert load(f"experiments/{family}_frozen.json")["method"] in variants
        ranks = pq.read_table(
            f"results/{family}/{split}_rankings.parquet",
            columns=["query_id", "method", "ids"],
        ).to_pylist()
        assert len(ranks) == count * n
        assert {(x["query_id"], x["method"]) for x in ranks} == {
            (q, m) for q in queries for m in variants
        }
        assert all(len(set(r["ids"])) == len(r["ids"]) == 10 for r in ranks)
        vis_rows.extend(group)
        vis_ranks.extend(ranks)
    assert len(rows(folder / "all_procedures.csv")) == len(
        rows(folder / "procedures.csv")
    ) + len(vis_rows)
    grids[split] = {(x["model"], x["method"]) for x in data}
    assert len(grids[split]) == len(data)
    for x in data + vis_rows:
        for metric in (
            "hit1",
            "hit5",
            "mrr10",
            "map10",
            "recall10",
            "ndcg10",
            "target5",
            "target10",
            "target_mrr",
        ):
            assert 0 <= float(x[metric]) <= 1 + 1e-10
        assert (
            0 <= float(x["p50_ms"]) <= float(x["p95_ms"]) and float(x["index_ms"]) > 0
        )
    pool = pq.read_table(folder / "pool.parquet").to_pylist()
    assert {(x["query_id"], i) for x in vis_ranks for i in x["ids"]} <= {
        (x["query_id"], x["meme_id"]) for x in pool
    }
    assert all(
        r["query_id"] in queries
        and grades[r["query_id"], r["meme_id"]] == r["relevance"]
        for r in pool
    )
    for m in config["models"]:
        table = pq.read_table(
            folder / m / "rankings.parquet", columns=["query_id", "method"]
        )
        pairs = set(zip(table[0].to_pylist(), table[1].to_pylist()))
        assert len(pairs) == table.num_rows
        assert pairs == {
            (q, method) for q in queries for model, method in grids[split] if m == model
        }
    print(split, n, len(data), len(rows(folder / "procedures.csv")), len(pool))
assert grids["dev"] == grids["test"]
assert (
    len(rows("results/test/intervals.csv"))
    == (len(grids["test"]) + 1 + sum(visuals.values())) * 9
)
scopes = ["validation"] if "--validation" in sys.argv else ["validation", "full"]
for scope in scopes:
    meta = load(f"artifacts/indexes/{scope}/meta.json")
    audit = load(f"artifacts/indexes/{scope}/audit.json")
    assert all(meta[k] == v for k, v in production.items())
    print(scope, meta["count"], audit["ocr_status"], audit["vlm_status"])
    for k in ("ocr_status", "vlm_status"):
        assert sum(audit[k].values()) == meta["count"]
        assert not audit[k].get("error")
    assert audit["vectors"]["desc"][0] == meta["count"]
    for family in visuals if scope == "validation" else ["mistral"]:
        vision = load(f"experiments/{family}_frozen.json")
        visual_path = Path("artifacts/embeddings") / family / scope
        vmeta = load(visual_path / "meta.json")
        ids = load(visual_path / "ids.json")
        matrix = np.load(visual_path / "vectors.npy", mmap_mode="r")
        assert all(vmeta[k] == v for k, v in vision.items())
        assert ids == pq.read_table(meta["file"], columns=["id"])["id"].to_pylist()
        assert vmeta["count"] == len(ids) == len(set(ids)) == meta["count"]
        assert (
            matrix.shape == (len(ids), vmeta["dimension"])
            and matrix.dtype == np.float32
        )
        norms = np.linalg.norm(matrix, axis=1)
        assert (
            np.isfinite(matrix).all() and (norms > 0).all() and (norms <= 1.00001).all()
        )
        if not vmeta["mode"].startswith("mix"):
            assert np.allclose(norms, 1, atol=1e-5)
    if scope == "full":
        showcase = load("experiments/showcase.json")
        assert len(showcase) == len(set(showcase)) == 8 and set(showcase) <= set(ids)
    assert meta["count"] == (
        100
        if scope == "validation"
        else pq.ParquetFile("data/full/memes.parquet").metadata.num_rows
    )
# Latency belongs only to the 100-image validation catalog, also in the final report.
latency = rows("results/validation/api_latency.csv")
expected_modes = {"auto", "bm25", "rrf", "ocr", "desc", "rerank", "mistral", "vision"}
assert {x["mode"] for x in latency} == expected_modes
assert len(latency) == len(expected_modes) and all(
    int(x["n"]) == 80 and int(x["size"]) == 100 for x in latency
)
samples = load("results/validation/api_samples.json")
assert len(samples) == 80 * len(expected_modes)
assert len({(x["query_id"], x["mode"]) for x in samples}) == 80 * len(expected_modes)
assert all(x["http_ms"] > 0 and x["engine_ms"] >= 0 for x in samples)
print("OK")
