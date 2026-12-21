"""Fixed humor rankings learned from the two sealed personal sessions only."""

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC

from experiments.quality.adapt import inputs
from experiments.quality.context import CONTROL, indexed, read
from experiments.quality.evaluate import TEST
from experiments.quality.model import D, M, N, R, linear
from experiments.quality.train import TRAIN

EXTRA = (N, D, "nf4_desc")


def _training(rows):
    features, targets, _, _, _, catalogue = inputs(extra_fields=EXTRA)
    pilot = [r["id"] for r in read(TRAIN) + read(TEST)]
    archive = {r["id"] for r in read(CONTROL)["items"]}
    seen = set(pilot) | archive
    for row in rows:
        if row["sha256"] in seen:
            raise ValueError("Personal training overlap")
        if catalogue[row["id"]]["sha256"] != row["sha256"]:
            raise ValueError("Mismatched catalogue record")

    return features, targets[:, 0], len(pilot)


def _pairwise(x, y, split, test):
    """Prefer positives over negatives within each source, weighting by source size."""
    pairs, weights = [], []
    for part in (slice(None, split), slice(split, None)):
        a, b = x[part][y[part] == 1], x[part][y[part] == 0]
        diff = (a[:, None] - b).reshape(-1, x.shape[1])
        pairs.append(diff)
        weights.append(np.full(len(diff), len(x[part]) / (2 * len(diff))))
    # Both orientations ensure symmetry. Total weight equals the training size.
    diff = np.vstack(pairs)
    weight = np.concatenate(weights)
    positive = np.ones(len(diff), int)
    ranker = LogisticRegression(fit_intercept=False, alpha=0.5, max_iter=300)
    ranker.fit(
        np.vstack([diff, -diff]),
        np.r_[positive, 1 - positive],
        sample_weight=np.tile(weight, 2),
    )
    return ranker.decision_function(test)


def _scores(train, y, split, test):
    x, query = train[M], test[M]

    def logistic(name, part=slice(None)):
        w, b = linear(train[name][part], y[part], None, name)
        return test[name] @ w + b

    # Remove between-source shifts before fitting a shared regression.
    def centered(values):
        return np.concatenate([v - v.mean(axis=0) for v in np.split(values, [split])])

    ridge = Ridge(alpha=1.0, fit_intercept=False).fit(centered(x), centered(y))
    svm = SVC(kernel="rbf", gamma=1.0, C=2.0, class_weight="balanced").fit(x, y)
    # linear() normalizes each margin by its training standard deviation.
    ocr = (logistic(R) + logistic(N)) / 2
    desc = (logistic(D) + logistic("nf4_desc")) / 2
    return {
        "personal_pilot": logistic(M, slice(None, split)),
        "personal_archive": logistic(M, slice(split, None)),
        "personal_centered": ridge.predict(query - x[split:].mean(axis=0)),
        "personal_pairwise": _pairwise(x, y, split, query),
        "personal_rbf": svm.decision_function(query),
        "personal_ocr": ocr,
        "personal_desc": desc,
        "personal_mix": 0.6 * logistic(M) + 0.2 * (ocr + desc),
    }


def predictors(rows):
    """Return one out-of-sample score per catalogue row, preserving input order.

    The caller checks near-duplicate groups against the personal sessions.
    No scaling, model fitting or model choice uses the target batch.
    """
    train, y, split = _training(rows)
    keys = [row["id"] for row in rows]
    test = {name: indexed(name, keys) for name in train}
    scores = _scores(train, y, split, test)
    if any(
        s.shape != (len(rows),) or not np.isfinite(s).all() for s in scores.values()
    ):
        raise ValueError("Invalid transfer predictions")
    return scores
