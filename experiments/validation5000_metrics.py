"""Evaluate ranks by the designated target; other potentially relevant memes are unjudged."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path("data/validation5000/final")
RUN = Path("results/validation5000/run")
CUTS = (1, 4, 5, 10, 12, 20, 100)
SEED = 7195
SAMPLES = 5000


def load_rows(path, key):
    rows = pq.read_table(path).to_pylist()
    result = {r[key]: r for r in rows}
    if len(result) != len(rows) or None in result:
        raise ValueError(f"{path}: duplicate or missing {key}")
    return result


def rank(target, ids, valid_ids):
    if not isinstance(ids, list) or len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError("Each ranking must contain exactly 100 unique IDs")
    if not set(ids) <= valid_ids:
        raise ValueError("A ranking contains IDs outside the index")
    try:
        return ids.index(target) + 1
    except ValueError:
        return 101


def values(positions):
    p = np.asarray(positions)
    result = {f"hit@{k}": float(np.mean(p <= k)) for k in CUTS}
    result.update({f"hit@{k}_count": int(np.sum(p <= k)) for k in CUTS})
    result["mrr@10"] = float(np.mean(np.where(p <= 10, 1 / p, 0)))
    for k in (4, 10, 12):
        result[f"ndcg@{k}"] = float(np.mean(np.where(p <= k, 1 / np.log2(p + 1), 0)))
    result["recall@10"] = result["hit@10"]
    return result


def comparisons(before, after, rng):
    b = np.asarray(before)
    a = np.asarray(after)
    output = {}
    for label, base, current in (
        ("hit@1", (b <= 1).astype(float), (a <= 1).astype(float)),
        ("hit@4", (b <= 4).astype(float), (a <= 4).astype(float)),
        ("hit@12", (b <= 12).astype(float), (a <= 12).astype(float)),
        ("mrr@10", np.where(b <= 10, 1 / b, 0), np.where(a <= 10, 1 / a, 0)),
    ):
        difference = current - base
        boot = np.empty(SAMPLES)
        for start in range(0, SAMPLES, 100):
            end = min(start + 100, SAMPLES)
            boot[start:end] = difference[
                rng.integers(0, len(b), (end - start, len(b)))
            ].mean(axis=1)
        low, high = np.quantile(boot, (0.025, 0.975))
        output[label] = {
            "delta": float(difference.mean()),
            "gains": int((difference > 0).sum()),
            "losses": int((difference < 0).sum()),
            "ties": int((difference == 0).sum()),
            "bootstrap_95_ci": [float(low), float(high)],
        }
    return output


def evaluate(input_path, data, out):
    queries = load_rows(data / "queries.parquet", "query_id")
    expected = load_rows(data / "expected.parquet", "query_id")
    memes = load_rows(data / "memes.parquet", "id")
    ranks = load_rows(input_path, "query_id")
    if queries.keys() != expected.keys() or ranks.keys() != queries.keys():
        raise ValueError(
            "Rankings, queries, and expected targets must have exactly the same query IDs"
        )
    ids = set(memes)
    rows = []
    for key in sorted(queries):
        q, e, r = queries[key], expected[key], ranks[key]
        if e["meme_id"] != q["target_meme_id"] or e["meme_id"] not in ids:
            raise ValueError(f"Target mismatch for {key}")
        if (
            e["visually_reviewed"] != q["visually_reviewed"]
            or memes[e["meme_id"]]["split"] != q["split"]
        ):
            raise ValueError(f"Split/review mismatch for {key}")
        before, after = (
            rank(e["meme_id"], r["before"], ids),
            rank(e["meme_id"], r["after"], ids),
        )
        if set(r["before"]) != set(r["after"]):
            raise ValueError(f"Candidate set changed for {key}")
        rows.append((q, before, after, r["edge_ms"]))
    groups = {
        "dev": lambda q: q["split"] == "dev",
        "test": lambda q: q["split"] == "test",
        "dev_reviewed": lambda q: q["split"] == "dev" and q["visually_reviewed"],
        "test_reviewed": lambda q: q["split"] == "test" and q["visually_reviewed"],
        "test_auto": lambda q: q["split"] == "test" and not q["visually_reviewed"],
        "test_reviewed_short": lambda q: (
            q["split"] == "test"
            and q["visually_reviewed"]
            and len(q["query_text"].split()) <= 3
        ),
        "test_reviewed_long": lambda q: (
            q["split"] == "test"
            and q["visually_reviewed"]
            and len(q["query_text"].split()) > 3
        ),
        "all": lambda q: True,
    }
    rng = np.random.default_rng(SEED)
    results = {
        "protocol": {
            "positive": "only designated target, all other memes unjudged",
            "bootstrap_seed": SEED,
            "bootstrap_samples": SAMPLES,
            "bootstrap_unit": "query",
            "short_words": "<=3 whitespace-separated words",
            "rank_depth": 100,
        },
        "groups": {},
    }
    flattened = []
    for name, predicate in groups.items():
        selected = [(b, a, ms) for q, b, a, ms in rows if predicate(q)]
        if not selected:
            results["groups"][name] = {
                "n": 0,
                "before": None,
                "after": None,
                "paired": None,
            }
            continue
        b, a, ms = map(list, zip(*selected))
        result = {
            "n": len(selected),
            "before": values(b),
            "after": values(a),
            "paired": comparisons(b, a, rng),
            "edge_ms_concurrent": {
                "mean": float(np.mean(ms)),
                "median": float(np.median(ms)),
                "p95": float(np.quantile(ms, 0.95)),
            },
        }
        results["groups"][name] = result
        for stage in ("before", "after"):
            flattened.append(
                {"group": name, "stage": stage, "n": len(selected), **result[stage]}
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    if flattened:
        with (out / "metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=flattened[0].keys())
            writer.writeheader()
            writer.writerows(flattened)
    pairs = []
    for name, result in results["groups"].items():
        if result["paired"] is None:
            continue
        for metric, item in result["paired"].items():
            pairs.append(
                {
                    "group": name,
                    "n": result["n"],
                    "metric": metric,
                    "delta": item["delta"],
                    "gains": item["gains"],
                    "losses": item["losses"],
                    "ties": item["ties"],
                    "ci_low": item["bootstrap_95_ci"][0],
                    "ci_high": item["bootstrap_95_ci"][1],
                }
            )
    if pairs:
        with (out / "paired.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=pairs[0].keys())
            writer.writeheader()
            writer.writerows(pairs)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RUN / "ranks.parquet")
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    evaluate(args.input, args.data, args.out)
