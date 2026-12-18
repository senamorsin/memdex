"""Paired image-level bootstrap for all reported test outcomes and methods."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.evaluate import save_csv

metrics = [
    "hit1",
    "hit5",
    "mrr10",
    "ndcg10",
    "recall10",
    "map10",
    "target5",
    "target10",
    "target_mrr",
]


def calculate():
    top = Path("results/test")
    cfg = json.loads(Path("experiments/frozen.json").read_text())
    selected = cfg["production"]
    queries = pq.read_table("data/queries.parquet", filters=[("split", "=", "test")]).to_pylist()
    q2id = {q["query_id"]: q["target_meme_id"] for q in queries}
    ids = sorted(set(q2id.values()))
    assert len(ids) == 40
    positions = {mid: i for i, mid in enumerate(ids)}
    bootstrap = np.random.default_rng(42).integers(0, len(ids), size=(10000, len(ids)))
    weights = np.stack([np.bincount(block, minlength=len(ids)) for block in bootstrap]) / len(ids)

    def values(rows):
        mat = np.zeros((len(ids), len(metrics)))
        assert sorted(q["query_id"] for q in rows) == sorted(q2id)
        for q in rows:
            mat[positions[q2id[q["query_id"]]]] += [q[k] for k in metrics]
        return mat / 4

    def load(model):
        data = defaultdict(list)
        for q in pq.read_table(
            top / model / "rankings.parquet", columns=["query_id", "method"] + metrics
        ).to_pylist():
            data[q["method"]].append(q)
        return {k: values(rows) for k, rows in data.items()}

    key = selected["vlm"] + ":" + selected["method"] + ":dense"
    baseline = load(selected["model"])[key]
    output = []

    def record(model, method, v):
        samples = weights @ v
        delta = weights @ (v - baseline)
        summary = np.quantile(samples, [0.025, 0.975], axis=0)
        diff = np.quantile(delta, [0.025, 0.975], axis=0)
        for i, k in enumerate(metrics):
            output.append(
                dict(
                    model=model,
                    method=method,
                    metric=k,
                    mean=v.mean(axis=0)[i],
                    lo=summary[0, i],
                    hi=summary[1, i],
                    minus_selected=(v - baseline).mean(axis=0)[i],
                    delta_lo=diff[0, i],
                    delta_hi=diff[1, i],
                )
            )

    for model in cfg["models"]:
        for method, v in load(model).items():
            record(model, method, v)
    other = pq.read_table("results/rerank/winner/test_rankings.parquet").to_pylist()
    record(selected["model"], key + ":edge", values([row for row in other if row["top_k"]]))
    from src.vision import PROFILES

    for spec in PROFILES:
        direct = defaultdict(list)
        for row in pq.read_table(spec.out / "test_rankings.parquet").to_pylist():
            direct[row["method"]].append(row)
        for method, group in direct.items():
            record(spec.name, method, values(group))
    save_csv(top / "intervals.csv", output)
    print(len(output), "bootstrap intervals")


if __name__ == "__main__":
    calculate()
