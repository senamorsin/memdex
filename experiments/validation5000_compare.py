"""Cross-check identical pools, compute target recall with paired uncertainty."""

import argparse
import csv
import json
from itertools import combinations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.validation5000_metrics import (
    DATA,
    RUN,
    SEED,
    comparisons,
    load_rows,
    rank,
    values,
)
from src.fusion import refine

MODELS = ("edge", "bge", "chopper", "jina")


def export(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def positions(model, queries, ids, before):
    folder = RUN if model == "edge" else RUN.parent / model
    rows = load_rows(folder / "ranks.parquet", "query_id")
    if rows.keys() != queries.keys():
        raise ValueError(f"{model} lacks complete predictions")
    output = {}
    for qid, row in rows.items():
        pool = before[qid]["before"]
        logits = np.asarray(row["logits"], np.float32)
        if (
            logits.shape != (20,)
            or not np.isfinite(logits).all()
            or row["before"] != pool
        ):
            raise ValueError(f"{model} invalid candidates or logits")
        order = refine(
            np.asarray(before[qid]["scores"], np.float32), logits, 20, 0.25, True
        )
        if (
            row["after"] != [pool[i] for i in order] + pool[20:]
            or row["after"][0] != pool[0]
        ):
            raise ValueError(f"{model} order differs from frozen profile")
        output[qid] = rank(queries[qid]["target_meme_id"], row["after"], ids)
    return output


def evaluate(models):
    queries = load_rows(DATA / "queries.parquet", "query_id")
    truth = load_rows(DATA / "expected.parquet", "query_id")
    reviewed = load_rows(DATA / "qrels.parquet", "query_id")
    images = load_rows(DATA / "memes.parquet", "id")
    ids = set(images)
    before = load_rows(RUN / "before.parquet", "query_id")
    assert (
        len(queries) == len(ids) == 5000
        and queries.keys() == truth.keys() == before.keys()
    )
    assert (
        ids
        == {r["target_meme_id"] for r in queries.values()}
        == set(json.loads((RUN / "ids.json").read_text()))
    )
    assert set(reviewed) == {q for q, r in queries.items() if r["visually_reviewed"]}
    folds = {"dev": set(), "test": set()}
    for key, q in queries.items():
        target = q["target_meme_id"]
        assert truth[key]["meme_id"] == target
        assert images[target]["split"] == q["split"]
        folds[q["split"]].add(images[target]["phash_group"])
        if key in reviewed:
            assert (
                reviewed[key]["relevance"] == 2 and reviewed[key]["meme_id"] == target
            )
    assert folds["dev"].isdisjoint(folds["test"])
    result = {
        "none": {
            k: rank(queries[k]["target_meme_id"], v["before"], ids)
            for k, v in before.items()
        }
    }
    for model in models:
        result[model] = positions(model, queries, ids, before)
    order = sorted(queries)
    groups = {"all": order}
    for split in ("dev", "test"):
        group = [k for k in order if queries[k]["split"] == split]
        groups[split] = group
        groups[split + "_reviewed"] = [k for k in group if k in reviewed]
        groups[split + "_auto"] = [k for k in group if k not in reviewed]
        for lo, hi, label in [(1, 1, "1"), (2, 3, "2-3"), (4, 999, "4+")]:
            groups[split + "_words_" + label] = [
                k for k in group if lo <= len(queries[k]["query_text"].split()) <= hi
            ]
    assert [
        len(groups[g]) for g in ("dev", "test", "dev_reviewed", "test_reviewed")
    ] == [3000, 2000, 318, 210]
    records = []
    pairs = []
    for group, keys in groups.items():
        if not keys:
            continue
        vectors = {
            name: np.asarray([data[k] for k in keys]) for name, data in result.items()
        }
        for name, vec in vectors.items():
            records.append(dict(group=group, model=name, n=len(keys), **values(vec)))
        if group not in ("dev", "dev_reviewed", "test", "test_reviewed", "all"):
            continue
        for baseline, candidate in combinations(vectors, 2):
            comparison = comparisons(
                vectors[baseline], vectors[candidate], np.random.default_rng(SEED)
            )
            for metric, c in comparison.items():
                lo, hi = c.pop("bootstrap_95_ci")
                pairs.append(
                    dict(
                        group=group,
                        baseline=baseline,
                        model=candidate,
                        metric=metric,
                        lo=lo,
                        hi=hi,
                        **c,
                    )
                )
    per_query = [
        {
            "query_id": key,
            "split": queries[key]["split"],
            "reviewed": key in reviewed,
            **{
                name: (col[key] if col[key] <= 100 else None)
                for name, col in result.items()
            },
        }
        for key in order
    ]
    pq.write_table(
        pa.Table.from_pylist(per_query), RUN / "positions.parquet", compression="zstd"
    )
    export(RUN / "comparison.csv", records)
    export(RUN / "deltas.csv", pairs)
    print(
        "Validated",
        list(result),
        "on",
        len(order),
        "queries, all candidate pools identical.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    evaluate(parser.parse_args().models)
