"""Re-run the entire selection procedure inside each development fold, without test votes."""

from collections import Counter

import numpy as np

from experiments.quality.context import AXES, OUT, labels, mem_manifests, put, read
from experiments.quality.metrics import compare
from experiments.quality.model import (
    CANDIDATES,
    CATEGORIES,
    FEATURES,
    FOLDS,
    PROFILES,
    REPEATS,
    WEAK,
    M,
    combine,
    gather,
    head,
    predict,
    predict_oof,
    prepare_weak,
    splits,
)
from experiments.quality.train import OOF, TRAIN, choose, verify_freeze


def select(data, target, weak):
    inner = splits(target)
    estimated = {
        method: predict_oof(method, data, target, weak, inner)
        for method in PROFILES
        if method in CANDIDATES
    }
    winners = []
    for i in range(len(AXES)):
        stats = {
            k: compare(target[:, i], v[:, :, i], estimated[M][:, :, i])
            for k, v in estimated.items()
            if not i or k not in WEAK
        }
        winners.append(choose(stats, CANDIDATES, M))
    axes = [estimated[k][:, :, i] for i, k in enumerate(winners)]
    joint = {name: combine(*axes, name) for name in CATEGORIES}
    scores = {k: compare(target[:, 2], v, joint["min_axes"]) for k, v in joint.items()}
    return winners, choose(scores, CATEGORIES, "min_axes")


def run():
    frozen = verify_freeze()
    train = read(TRAIN)
    keys = [r["id"] for r in train]
    target = labels(train)
    outer = splits(target)
    data = gather(keys, FEATURES)
    study = [r["id"] for m in mem_manifests(True) for r in read(m)["items"]]
    weak, _ = prepare_weak(study)
    with np.load(OOF) as ref:
        if ref["ids"].tolist() != keys or not np.array_equal(ref["labels"], target):
            raise ValueError("different cohort")
        for (_, valid), mask in zip(outer, ref["validation"], strict=True):
            if not np.array_equal(np.sort(valid), np.flatnonzero(mask)):
                raise ValueError("different folds")
        base = ref[M].copy()
    base[:, :, 2] = np.minimum(base[:, :, 0], base[:, :, 1])
    predictions = np.full_like(base, np.nan)
    counts = {k: Counter() for k in (*AXES, "mode")}
    for i, (fit, valid) in enumerate(outer):
        x = {k: v[fit] for k, v in data.items()}
        y = target[fit]
        chosen, mode = select(x, y, weak)
        params = [head(name, j, x, y, weak) for j, name in enumerate(chosen)]
        predictions[i // FOLDS, valid] = predict(
            params, {k: v[valid] for k, v in data.items()}, mode
        )[:, :3]
        for scale, choice in zip(counts, [*chosen, mode], strict=True):
            counts[scale][choice] += 1
        print(i + 1, len(outer), chosen, mode, flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("missing predictions")
    metrics = {}
    for j, label in enumerate(AXES):
        reference = base[:, :, j]
        metrics[label] = {
            "selection": compare(target[:, j], predictions[:, :, j], reference),
            "baseline": compare(target[:, j], reference, reference),
        }
    stats = {
        "n": frozen["n_train"],
        "repeats": REPEATS,
        "folds": FOLDS,
        "selections": counts,
        "metrics": metrics,
        "baseline": "Mistral image with the minimum of the two axes",
    }
    put(OUT / "nested.json", stats)
    print(
        {k: {m: round(v["auc"], 4) for m, v in r.items()} for k, r in metrics.items()}
    )


if __name__ == "__main__":
    run()
