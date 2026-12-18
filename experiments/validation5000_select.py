"""Choose each model's weight and top-one policy only on dev, then apply once to test."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_compare import export
from experiments.validation5000_metrics import (
    DATA,
    RUN,
    SEED,
    comparisons,
    load_rows,
    values,
)
from src.fusion import refine

SPEC = Path("experiments/validation5000_protocol.json")


def target_positions(scores, logits, before, alpha, keep_first):
    if alpha == 0:
        return before.copy()
    order = refine(scores, logits, 20, alpha, keep_first)
    pos = (order == (before - 1)[:, None]).argmax(axis=1) + 1
    return np.where(before <= 20, pos, before)


def objective(metrics, names):
    return float(np.mean([metrics[x] for x in names]))


def select(dev, config, scores, logits, base):
    assert dev.dtype == np.bool_ and dev.sum() == 3000
    grid = []
    for alpha in config["alpha"]:
        for keep in config["keep_first"]:
            if alpha == 0 and not keep:
                continue
            ranks = target_positions(scores[dev], logits[dev], base[dev], alpha, keep)
            metrics = values(ranks)
            grid.append(
                dict(
                    alpha=alpha,
                    keep_first=keep,
                    objective=objective(metrics, config["metrics"]),
                    **metrics,
                )
            )
    best = max(
        grid, key=lambda item: (item["objective"], -item["alpha"], item["keep_first"])
    )
    return best, grid


def main():
    if (
        hashlib.sha256(SPEC.read_bytes()).hexdigest()
        != (RUN / "protocol.sha256").read_text().split()[0]
    ):
        raise ValueError("Selection plan changed")
    cfg = json.loads(SPEC.read_text())
    queries = load_rows(DATA / "queries.parquet", "query_id")
    pool = load_rows(RUN / "before.parquet", "query_id")
    rows = pq.read_table(RUN / "positions.parquet").to_pylist()
    keys = [row["query_id"] for row in rows]
    dev = np.array([queries[k]["split"] == "dev" for k in keys])
    checked = np.array([queries[k]["visually_reviewed"] for k in keys])
    scores = np.array([pool[k]["scores"] for k in keys], np.float32)
    base = np.array([row["none"] or 101 for row in rows])
    fixed = np.array([row["edge"] or 101 for row in rows])
    grid = []
    selected = {}
    rank_by_model = {"none": base, "edge_current": fixed}
    for model in cfg["candidates"]:
        path = (RUN if model == "edge" else RUN.parent / model) / "ranks.parquet"
        logits_by_key = {
            r["query_id"]: r["logits"]
            for r in pq.read_table(path, columns=["query_id", "logits"]).to_pylist()
        }
        logits = np.asarray([logits_by_key[k] for k in keys], np.float32)
        assert np.isfinite(logits).all() and logits.shape == (5000, 20)
        winner, history = select(dev, cfg["dev_search"], scores, logits, base)
        selected[model] = {
            name: winner[name] for name in ("alpha", "keep_first", "objective")
        }
        grid.extend({"model": model, **g} for g in history)
        rank_by_model[model] = target_positions(
            scores, logits, base, winner["alpha"], winner["keep_first"]
        )
    export(RUN / "dev_grid.csv", grid)
    selected["dev_winner"] = max(selected, key=lambda m: selected[m]["objective"])
    (RUN / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    tables = []
    pairs = []
    for name, mask in (
        ("dev", dev),
        ("dev_reviewed", dev & checked),
        ("test", ~dev),
        ("test_reviewed", ~dev & checked),
        ("all", np.ones_like(dev)),
    ):
        for model, positions in rank_by_model.items():
            metrics = values(positions[mask])
            tables.append(
                dict(
                    group=name,
                    model=model,
                    n=int(mask.sum()),
                    objective=objective(metrics, cfg["dev_search"]["metrics"]),
                    **metrics,
                )
            )
            for metric, delta in comparisons(
                fixed[mask], positions[mask], np.random.default_rng(SEED)
            ).items():
                lo, hi = delta.pop("bootstrap_95_ci")
                pairs.append(
                    dict(
                        group=name,
                        model=model,
                        baseline="edge_current",
                        metric=metric,
                        lo=lo,
                        hi=hi,
                        **delta,
                    )
                )
    # Compare independently tuned alternatives directly on held-out targets.
    from itertools import combinations

    for group, mask in (("test", ~dev), ("test_reviewed", ~dev & checked)):
        for baseline, candidate in combinations(cfg["candidates"], 2):
            for metric, delta in comparisons(
                rank_by_model[baseline][mask],
                rank_by_model[candidate][mask],
                np.random.default_rng(SEED),
            ).items():
                lo, hi = delta.pop("bootstrap_95_ci")
                pairs.append(
                    {
                        "group": group,
                        "model": candidate,
                        "baseline": baseline,
                        "metric": metric,
                        "lo": lo,
                        "hi": hi,
                        **delta,
                    }
                )
    export(RUN / "selected_metrics.csv", tables)
    export(RUN / "selected_deltas.csv", pairs)
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
