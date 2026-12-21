"""Exploratory source controls using only development ratings, never the sealed test."""

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from experiments.quality.catalogue import POOL, PRIORITY
from experiments.quality.context import (
    AXES,
    OUT,
    ROOT,
    embed,
    indexed,
    labels,
    put,
    read,
)
from experiments.quality.encode import load
from experiments.quality.metrics import report
from experiments.quality.model import FOLDS, REPEATS, SEED, M, gather, linear, splits
from experiments.quality.train import TRAIN, verify_freeze

CHANNELS = ("memachh", "nish_memes", "dead_cat_part1", "catalogue")


def pool():
    inventory = load(ROOT / "inventory.parquet")
    keys = []
    origin = []
    parts = {}
    for folder in ("mem", "extra", "weak"):
        rows = load(ROOT / folder / "images.parquet")
        batch = [
            k
            for k in rows
            if not inventory[k]["archive_group"]
            and (folder == "weak" or not inventory[k]["study_roles"])
        ]
        parts[folder] = batch
        keys += batch
        origin += [rows[k].get("source", "memachh") for k in batch]
    archive = (
        np.random.default_rng(SEED)
        .choice(sorted(set(read(POOL)) - set(read(PRIORITY))), 500, replace=False)
        .tolist()
    )
    origin += ["catalogue"] * len(archive)
    groups = np.array([CHANNELS.index(t) for t in origin])
    if len(set(keys)) != len(keys):
        raise ValueError("reused source")
    values = np.vstack(
        [
            *[embed(ROOT / sub, M, subset) for sub, subset in parts.items()],
            indexed(M, archive),
        ]
    )
    return groups, values


def remove(x, directions):
    return x - (x @ directions.T) @ directions if len(directions) else x


def nuisance_basis(x, classes, steps):
    """Project out successively learned channel classifiers on an independent, unlabeled set."""
    if steps == 0:
        return np.zeros((0, x.shape[1]))
    data = np.asarray(x, float)
    vectors = []
    for _ in range(steps):
        model = LogisticRegression(
            alpha=0.5, class_weight="balanced", max_iter=300, tol=1e-6
        )
        model.fit(data, classes)
        # One linear combination of the four multinomial class vectors is redundant.
        _, s, right = np.linalg.svd(model.coef_, full_matrices=False)
        basis = right[s > 1e-6 * s[0]]
        vectors.extend(basis)
        data = remove(data, basis)
    return np.linalg.qr(np.array(vectors).T, mode="reduced")[0].T


def source_probe(x, classes, fit, val, steps):
    axes = nuisance_basis(x[fit], classes[fit], steps)
    transformed = remove(x, axes)
    clf = LogisticRegression(alpha=0.5, class_weight="balanced", max_iter=300, tol=1e-6)
    clf.fit(transformed[fit], classes[fit])
    prob = clf.predict_proba(transformed[val])
    macro = float(roc_auc_score(classes[val], prob, multi_class="ovr"))
    return {
        "axes": len(axes),
        "source_auc": macro,
        "accuracy": float((clf.predict(transformed[val]) == classes[val]).mean()),
    }


def run():
    config = verify_freeze()
    if config["second"]:
        raise ValueError("Use a new auxiliary sample if the trained cohort changes")
    train = read(TRAIN)
    dev = gather([r["id"] for r in train], [M])
    y = labels(train)
    fold = splits(y)
    channels, all_x = pool()
    fit, valid = next(
        StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(
            all_x, channels
        )
    )
    result = {"observations": dict(Counter(CHANNELS[c] for c in channels))}
    for steps in [0, 1, 3, 6]:
        stats = {}
        axes = nuisance_basis(all_x, channels, steps)
        stats["visual_domain"] = source_probe(all_x, channels, fit, valid, steps)
        visual = remove(dev[M].astype(float), axes)
        extra = channels > 0
        extra &= channels < 3
        weak = {
            "source": np.array([CHANNELS[j] for j in channels[extra]]),
            "X": remove(all_x[extra].astype(float), axes),
        }
        out = np.zeros((REPEATS, len(train), 5))
        for i, (tr, va) in enumerate(fold):
            for j, (target, variant) in enumerate(
                [(0, M), (1, M), (2, M), (0, "weak_mix"), (0, "weak_nish")]
            ):
                known = tr[y[tr, target] >= 0]
                w, b = linear(visual[known], y[known, target], weak, variant)
                out[i // FOLDS, va, j] = visual[va] @ w + b
        for j, name in enumerate([*AXES, "weak_mix", "weak_nish"]):
            target = j if j < 3 else 0
            stats[name] = report(y[:, target], out[:, :, j].mean(0))
        result["passes_" + str(steps)] = stats
        print(
            steps,
            stats["visual_domain"],
            [round(stats[n]["auc"], 3) for n in (*AXES, "weak_mix", "weak_nish")],
        )
    put(OUT / "source_control.json", result)


if __name__ == "__main__":
    run()
