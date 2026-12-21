"""Exploratory weak supervision on independent extra images. No access to test answers."""

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from experiments.quality.context import (
    FROZEN,
    OUT,
    ROOT,
    digest,
    embed,
    labels,
    mem_manifests,
    put,
    read,
)
from experiments.quality.encode import load
from experiments.quality.expanded import EXPERIMENT, READY
from experiments.quality.metrics import compare
from experiments.quality.model import (
    FOLDS,
    REPEATS,
    SEED,
    M,
    N,
    gather,
    linear,
    splits,
)
from experiments.quality.train import OOF, TRAIN, verify_freeze

ORIGINS = ("memachh", "nish_memes", "dead_cat_part1")


def independent(features, references, limits, block=256):
    """Keep the first eligible item in a fixed order independent of the model scores."""
    keep = np.ones(len(next(iter(features.values()))), dtype=bool)
    stats = {}
    for field, t in limits.items():
        similar = (features[field] @ references[field].T).max(axis=1) >= t
        stats[field + "_study"] = int(similar.sum())
        keep &= ~similar
    stats["study_total"] = int((~keep).sum())
    for start in range(0, len(keep), block):
        size = min(block, len(keep) - start)
        neighbors = np.zeros((size, len(keep) - start), dtype=bool)
        for field, t in limits.items():
            mat = features[field]
            neighbors |= mat[start : start + size] @ mat[start:].T >= t
        for j, close in enumerate(neighbors):
            if keep[start + j]:
                keep[start + j + 1 :] &= ~close[j + 1 :]
    stats["internal"] = int((~keep).sum()) - stats["study_total"]
    return keep, stats


def source_model(x, sources):
    """Predict the collection only, balancing the two small/large positive channels."""
    labels = sources != ORIGINS[0]
    weights = np.zeros(len(x))
    for owner, mass in zip(ORIGINS, (0.50, 0.25, 0.25), strict=True):
        index = sources == owner
        if not index.any():
            raise ValueError(f"No images for {owner}")
        weights[index] = mass * len(x) / index.sum()
    model = LogisticRegression(alpha=0.5, max_iter=500, tol=1e-6)
    return model.fit(x, labels.astype(int), sample_weight=weights)


def whiten(x, unlabeled):
    """Shrink the covariance of unlabeled memachh toward a spherical distribution."""
    mean = unlabeled.mean(axis=0, dtype=np.float64)
    z = unlabeled - mean
    spectrum, basis = np.linalg.eigh((z.T @ z) / len(z))
    scale = np.sqrt((spectrum + spectrum.mean()) * 0.5)
    mapped = ((x - mean) @ basis) / scale
    return mapped / np.maximum(np.linalg.norm(mapped, axis=1, keepdims=True), 1e-8)


def experiments(target, manual, external, sources, methods):
    # Domain signals, centering and whitening depend on the independent extra corpus only.
    unlabeled = sources == "memachh"
    clf = source_model(external, sources)
    control_scores = clf.decision_function(external[unlabeled])
    score = (clf.decision_function(manual) - control_scores.mean()) / max(
        control_scores.std(), 1e-6
    )
    combined = np.column_stack((manual, 0.1 * score))
    white = whiten(np.vstack([manual, external]), external[unlabeled])
    manual_w, extra_w = np.split(white, [len(manual)])
    prior = {"X": external[~unlabeled], "source": sources[~unlabeled]}
    prior_w = {**prior, "X": extra_w[~unlabeled]}
    results = {}
    folds = splits(target)
    for method in methods:
        votes = np.full((REPEATS, len(manual)), np.nan)
        if method == "source_score":
            votes[:] = score
        else:
            x, weak, estimator = {
                "baseline": (manual, None, M),
                "stacked_source": (combined, None, M),
                "whitened": (manual_w, None, M),
                "whitened_weak": (manual_w, prior_w, "weak_mix"),
            }.get(method, (manual, prior, method))
            for i, (tr, val) in enumerate(folds):
                fit = tr[target[tr, 0] >= 0]
                w, b = linear(x[fit], target[fit, 0], weak, estimator)
                votes[i // FOLDS, val] = x[val] @ w + b
        if not np.isfinite(votes).all():
            raise ValueError("incomplete predictions")
        results[method] = votes
        print(method, flush=True)
    return results


def run():
    frozen = verify_freeze()
    protocol = read(EXPERIMENT)
    if (
        frozen["second"]
        or digest(FROZEN) != protocol["before"]
        or digest(ROOT / "inventory.parquet") != protocol["source"]
    ):
        raise ValueError("wrong inputs for the development comparison")
    training = read(TRAIN)
    y = labels(training)
    keys = [r["id"] for r in training]
    study = [r["id"] for p in mem_manifests(True) for r in read(p)["items"]]
    aux = load(READY / "images.parquet")
    if set(aux) & set(study):
        raise ValueError("overlap with the study")
    views = {name: embed(READY, name, list(aux)) for name in (M, N)}
    settings = protocol["dedup"]
    keep, audit = independent(
        views, gather(study, [M, N]), {M: settings["mistral"], N: settings["nf4"]}
    )
    x = views[M][keep]
    sources = np.array([r["source"] for r in aux.values()])[keep]
    populations = dict(Counter(sources.tolist()))
    print(populations, audit, flush=True)
    fit, val = next(
        StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(
            x, sources
        )
    )
    probe = source_model(x[fit], sources[fit])
    origin_auc = roc_auc_score(
        sources[val] != "memachh", probe.decision_function(x[val])
    )
    preds = experiments(y, gather(keys, [M])[M], x, sources, protocol["estimators"])
    with np.load(OOF) as ref:
        if keys != ref["ids"].tolist() or not np.allclose(
            preds["baseline"], ref[M][:, :, 0]
        ):
            raise ValueError("baseline changed")
    results = {k: compare(y[:, 0], v, preds["baseline"]) for k, v in preds.items()}
    put(
        OUT / "expanded.json",
        {
            "train": len(training),
            "origins": populations,
            "dedup": audit,
            "source_auc": float(origin_auc),
            "metrics": results,
            "protocol": digest(EXPERIMENT),
            "interpretation": "exploratory development scores only",
        },
    )
    print("Source AUC", round(origin_auc, 3))
    print({k: round(v["auc"], 3) for k, v in results.items()})


if __name__ == "__main__":
    run()
