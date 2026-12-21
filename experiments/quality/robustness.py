"""Sensitivity of the fixed model to training examples, with no transfer or test labels."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from experiments.quality.catalogue import POOL, SCORES
from experiments.quality.context import (
    OUT,
    ROOT,
    embed,
    indexed,
    labels,
    mem_manifests,
    put,
    read,
)
from experiments.quality.encode import load
from experiments.quality.model import WEAK, M, N, gather, head, prepare_weak
from experiments.quality.train import TRAIN, verify_freeze

BOOT = 400
SEED = 700932


def describe(values):
    return {
        "mean": float(np.mean(values)),
        "p05_median_p95": np.quantile(values, [0.05, 0.5, 0.95]).tolist(),
    }


def origin_check(keys):
    """Can a logistic probe separate sources? No source label is used to predict humor."""
    prior = [r["id"] for p in mem_manifests(True) for r in read(p)["items"]]
    samples = prior[:100]
    weak = load(ROOT / "weak/images.parquet")
    source_ids = {
        s: sorted([k for k in weak if weak[k]["source"] == s])
        for s in ("nish_memes", "dead_cat_part1")
    }
    refs = gather(samples, (M, N))
    pool = np.random.default_rng(SEED).choice(keys, size=300, replace=False).tolist()
    origins = {"archive": pool, **source_ids}
    report = {}
    for name, ids in origins.items():
        stats = {}
        for f in (M, N):
            x1 = refs[f]
            x2 = indexed(f, ids) if name == "archive" else embed(ROOT / "weak", f, ids)
            x = np.vstack([x1, x2])
            y = np.r_[np.zeros(len(x1), int), np.ones(len(x2), int)]
            folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
            pred = np.zeros(len(y))
            for fit, valid in folds.split(x, y):
                model = LogisticRegression(
                    alpha=0.5, class_weight="balanced", tol=1e-6
                ).fit(x[fit], y[fit])
                pred[valid] += model.decision_function(x[valid])
            stats[f] = {"source_auc": float(roc_auc_score(y, pred)), "n": len(y)}
        report[name] = stats
    return report


def axis_predictions(data, targets, resamples, method, axis, archive, weak):
    heads = [
        head(method, axis, {k: x[fit] for k, x in data.items()}, targets[fit], weak)
        for fit in resamples
    ]
    pred = np.stack([m["bias"] for m in heads])
    for key in heads[0]:
        if key == "bias":
            continue
        weights = np.column_stack([m[key] for m in heads])
        pred = pred + archive[key] @ weights
    return pred


def run():
    config = verify_freeze()
    train = read(TRAIN)
    target = labels(train)
    keys = read(POOL)
    data = gather([r["id"] for r in train], config["features"])
    archive = {
        name: (
            embed(ROOT / "catalogue", name, keys)
            if name.startswith("qv_") or name == "mistral_crop"
            else indexed(name, keys)
        )
        for name in config["features"]
    }
    rng = np.random.default_rng(SEED)
    fits = rng.choice(len(train), size=(BOOT, len(train)), replace=True)
    weak = None
    if config["selected"][0] in WEAK:
        weak, _ = prepare_weak(
            [r["id"] for p in mem_manifests(True) for r in read(p)["items"]]
        )
    modes = config["selected"]
    a, b = [
        axis_predictions(data, target, fits, modes[axis], axis, archive, weak)
        for axis in (0, 1)
    ]
    if config["mode"] == "raw":
        combo = axis_predictions(data, target, fits, modes[2], 2, archive, weak)
    elif config["mode"] == "mean_axes":
        combo = (a + b) / 2
    else:
        combo = np.minimum(a, b)
    scored = load(SCORES)
    initial = np.asarray([scored[k]["both"] for k in keys])
    assert np.all(np.diff(initial) <= 0)
    ranks = rankdata(-combo, axis=0, method="ordinal")
    original = np.arange(1, len(keys) + 1)
    freq = (ranks <= 20).mean(axis=1)
    results = {
        "n_train": len(train),
        "repetitions": BOOT,
        "n_pool": len(keys),
        "seed": SEED,
        "shared_top20": describe((ranks[:20] <= 20).sum(axis=0)),
        "shared_top100": describe((ranks[:100] <= 100).sum(axis=0)),
        "top20_still_top_decile": describe((ranks[:20] <= len(keys) / 10).sum(axis=0)),
        "fraction_same_side": describe(
            ((initial[:, None] >= 0) == (combo >= 0)).mean(axis=0)
        ),
        "spearman": describe(
            1
            - 6
            * ((ranks - original[:, None]) ** 2).sum(axis=0)
            / (len(keys) * (len(keys) ** 2 - 1))
        ),
        "number_half_time_top20": int((freq >= 0.5).sum()),
        "top20_ever": int((freq > 0).sum()),
        "origin": origin_check(keys),
    }
    q = np.quantile(ranks, [0.05, 0.5, 0.95], axis=1)
    tips = pa.table(
        {
            "id": keys,
            "rank": original,
            "rank05": q[0],
            "median": q[1],
            "rank95": q[2],
            "top20_fraction": freq,
            "top_decile_fraction": (ranks <= len(keys) / 10).mean(axis=1),
            "side_agreement": ((initial[:, None] >= 0) == (combo >= 0)).mean(axis=1),
        }
    )
    pq.write_table(tips, ROOT / "catalogue/stability.parquet", compression="zstd")
    put(OUT / "robustness.json", results)
    print(results)


if __name__ == "__main__":
    run()
