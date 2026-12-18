"""Combine measurements, enforce complete pools and select only on dev."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.evaluate import save_csv
from src.profiles import source
from src.vision import PROFILES


def data(split):
    root = Path("results") / split
    files = sorted(root.glob("*/metrics.csv"))
    rows = []
    pool = set()
    for f in files:
        for record in csv.DictReader(f.open()):
            row = {k: (v if k in ("model", "method") else float(v)) for k, v in record.items()}
            row["quality"] = sum(row[k] for k in ("hit5", "mrr10", "recall10", "ndcg10")) / 4
            rows.append(row)
        pool.update(
            (r["query_id"], r["meme_id"])
            for r in pq.read_table(f.parent / "pool.parquet").to_pylist()
        )
    visuals = [
        v.out / (split + "_pool.parquet")
        for v in PROFILES
        if (v.out / (split + "_pool.parquet")).exists()
    ]
    for visual in visuals:
        pool.update((r["query_id"], r["meme_id"]) for r in pq.read_table(visual).to_pylist())
    for path in Path("results/rerank").rglob(split + "_pool.parquet"):
        pool.update((r["query_id"], r["meme_id"]) for r in pq.read_table(path).to_pylist())
    qids = pq.read_table(
        "data/queries.parquet", columns=["query_id"], filters=[("split", "=", split)]
    )["query_id"].to_pylist()
    assert {q for q, i in pool} <= set(qids)
    labels = {
        (r["query_id"], r["meme_id"]): r["relevance"]
        for r in pq.read_table("data/qrels.parquet", filters=[("query_id", "in", qids)]).to_pylist()
    }
    assert pool <= labels.keys()
    pq.write_table(
        pa.Table.from_pylist(
            [dict(query_id=k[0], meme_id=k[1], relevance=labels[k]) for k in sorted(pool)]
        ),
        root / "pool.parquet",
    )
    rows.sort(key=lambda r: r["quality"], reverse=True)
    save_csv(root / "comparison.csv", rows)
    # Exclude repeated encoder-independent lexical baselines from unique procedure counts.
    unique = {}
    for row in sorted(rows, key=lambda r: r["model"]):
        lexical = row["method"].split(":")[-1] in ("raw", "norm", "lemma")
        key = ("bm25s" if lexical else row["model"], row["method"])
        if key in unique:
            assert all(
                unique[key][field] == row[field]
                for field in ("ndcg10", "mrr10", "hit5", "recall10")
            )
        else:
            unique[key] = dict(row, model=key[0])
    save_csv(root / "procedures.csv", sorted(unique.values(), key=lambda r: -r["quality"]))
    all_rows = list(unique.values())
    for visual in visuals:
        with open(visual.with_name(split + ".csv")) as f:
            for item in csv.DictReader(f):
                all_rows.append(
                    {k: (item[k] if k in ("model", "method") else float(item[k])) for k in rows[0]}
                )
    save_csv(root / "all_procedures.csv", sorted(all_rows, key=lambda r: -r["quality"]))
    return rows


def select(rows):
    # Budget per image includes upstream OCR if used, and one dense matrix per channel.
    feasible = [
        r
        for r in rows
        if r["method"].endswith(":dense")
        and ":mix" in r["method"]
        and r["index_ms"] <= 1000
        and r["p95_ms"] <= 50
        and "balanced" in r["method"]
    ]
    best = max(feasible, key=lambda r: r["quality"])
    print(best)
    return best


def freeze(rows):
    path = Path("experiments/frozen.json")
    if path.exists():
        raise FileExistsError("Selection already frozen")
    models = {r["model"] for r in rows}
    assert {
        "arctic",
        "bge",
        "e5",
        "giga",
        "mini",
        "kasya",
        "kasya16",
        "qv",
        "bgecpu",
        "bge8",
    } <= models
    assert len({frozenset(r["method"] for r in rows if r["model"] == m) for m in models}) == 1
    best = select(rows)
    vlm, method, _ = best["method"].split(":")
    config = dict(
        variants=sorted(set(r["method"].split(":")[0] for r in rows)),
        models=sorted(models),
        production=dict(model=best["model"], vlm=vlm, ocr=source(vlm), method=method),
    )
    path.write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.freeze and args.final:
        raise ValueError("Never select on test")
    rows = data("test" if args.final else "dev")
    if args.freeze:
        freeze(rows)
    elif not args.final:
        select(rows)
