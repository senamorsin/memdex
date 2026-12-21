"""Estimate a meme's appeal without the identity of the eventual viewer."""

import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split

from experiments.quality.team_models import SEED, _folds


def reserve(answers):
    rates = np.nanmean(answers, axis=1)
    return train_test_split(
        np.arange(len(rates)), test_size=0.30, random_state=SEED, stratify=rates >= 0.5
    )


def standardize(mat, fit):
    train = mat[fit]
    return (mat - train.mean(axis=0)) / np.maximum(train.std(axis=0), 1e-8)


def center(kernel, fit):
    # Normalize to unit *mean* squared length on training data.
    means = kernel[:, fit].mean(axis=1)
    centered = kernel - means[:, None] - means[None, :] + means[fit].mean()
    return centered / max(centered.diagonal()[fit].mean(), 1e-8)


def kernel_predict(kernel, fit, test, y, penalty):
    train = kernel[np.ix_(fit, fit)]
    coef = solve(train + penalty * np.eye(len(fit)), y - y.mean(), assume_a="pos")
    return kernel[np.ix_(test, fit)] @ coef


def neighbors(kernel, fit, test, y, k=15):
    sim = kernel[np.ix_(test, fit)]
    near = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    return y[near].mean(axis=1) - y.mean()


def predict(data, fit, test):
    answers, fixed, compact, kernels = data
    # Training labels are the only reactions accessed by this function.
    seen = answers[fit]
    y = np.nanmean(seen, axis=1)
    base = fixed["v2"]
    z = standardize(base, fit)
    result = {name: x[test] for name, x in fixed.items()}
    text = sum(kernels[k] for k in ("nf4_ocr", "bge_ocr")) / 2
    meaning = sum(kernels[k] for k in ("nf4_meaning", "bge_meaning")) / 2
    image = kernels["mistral_image"]
    joint = 0.5 * image + 0.25 * (text + meaning)
    blocks = {
        name: np.clip(standardize(x.astype(float), fit), -4, 4)
        for name, x in compact.items()
    }
    small = np.column_stack(list(blocks.values()))
    models = {
        **kernels,
        "joint": joint,
        "rbf": np.exp(2 * (joint - 1)),
        **{name: x @ x.T for name, x in blocks.items()},
        "compact": small @ small.T,
    }
    for name, mat in models.items():
        kernel = center(mat, fit)
        penalty = 40 if name in blocks or name == "compact" else 4
        result["ridge_" + name] = kernel_predict(kernel, fit, test, y, penalty)
    for name, mat in [("image", image), ("joint", joint)]:
        result["knn_" + name] = neighbors(mat, fit, test, y)
    tree = ExtraTreesRegressor(
        n_estimators=96, min_samples_leaf=6, max_features=0.5, random_state=SEED
    )
    tree.fit(small[fit], y)
    result["trees"] = tree.predict(small[test]) - y.mean()

    # Fixed effects estimated on this training fold. Shared items give more
    # information about response bias, but no additional weight at evaluation.
    shift = np.nanmean(seen, axis=0) - np.nanmean(seen)
    adjusted = np.nanmean(seen - shift, axis=1)
    residual = adjusted - 0.08 * z[fit]
    for name in ("joint", "mistral_image", "compact"):
        kernel = center(models[name], fit)
        result["adjusted_" + name] = kernel_predict(kernel, fit, test, adjusted, 8)
        correction = kernel_predict(
            kernel, fit, test, residual, 80 if name == "compact" else 16
        )
        result["prior_" + name] = z[test] + correction / 0.08
    return result


def crossfit(data, subset, folds=None):
    if folds is None:
        folds = _folds(np.nanmean(data[0][subset], axis=1))
    out = {}
    counts = np.zeros(len(subset), int)
    for fit, test in folds:
        if np.intersect1d(subset[fit], subset[test]).size:
            raise ValueError("A meme is in both partitions")
        scores = predict(data, subset[fit], subset[test])
        for name, value in scores.items():
            out.setdefault(name, np.full(len(subset), np.nan))[test] = value
        counts[test] += 1
    if np.any(counts != 1) or not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Missing or repeated predictions")
    return out


def auc(answers, score):
    """Weighted pairwise ROC AUC, equivalent to expanding the individual votes."""
    rate = np.nanmean(answers, axis=1)
    _, inv = np.unique(score, return_inverse=True)
    pos = np.bincount(inv, weights=rate)
    neg = np.bincount(inv, weights=1 - rate)
    return float((pos @ (neg.cumsum() - 0.5 * neg)) / (pos.sum() * neg.sum()))
