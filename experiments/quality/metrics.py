"""Metrics for small, single-rater studies. Count only known outcomes per question."""

from math import sqrt

import numpy as np
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, roc_auc_score


def wilson(success, n):
    if not n:
        return None
    z = 1.959963984540054
    phat = success / n
    scale = 1 + z * z / n
    center = (phat + z * z / 2 / n) / scale
    delta = z * sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / scale
    return [max(0.0, center - delta), min(1.0, center + delta)]


def bootstrap(y, scores, draws=5000, seed=4812):
    """Resample independent items within each class. Tied AUC and AP are exact."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if not len(pos) or not len(neg):
        return {}
    # Scores are fixed, so resample the class-specific masses at each distinct threshold.
    values, idx = np.unique(scores, return_inverse=True)
    n = len(values)

    def sample(mask):
        mass = np.bincount(idx[mask], minlength=n) / len(mask)
        return rng.multinomial(len(mask), mass, size=draws)[:, ::-1]

    yes = sample(pos)
    no = sample(neg)
    tp = np.cumsum(yes, axis=1)
    fp = np.cumsum(no, axis=1)
    precision = tp / np.maximum(tp + fp, 1)
    ap = (yes * precision).sum(1) / len(pos)
    auc = (no * (tp - 0.5 * yes)).sum(1) / (len(pos) * len(neg))
    selected = values[::-1] >= 0
    bal = 0.5 * (
        yes[:, selected].sum(1) / len(pos) + no[:, ~selected].sum(1) / len(neg)
    )
    return {
        k: np.quantile(v, [0.025, 0.975]).tolist()
        for k, v in (("auc", auc), ("ap", ap), ("balanced_accuracy", bal))
    }


def report(y, scores, intervals=False):
    valid = y >= 0
    y, scores = np.asarray(y[valid], int), np.asarray(scores[valid], float)
    n = len(y)
    if not n:
        return {"n": 0}
    if not np.all(np.isfinite(scores)) or not np.isin(y, [0, 1]).all():
        raise ValueError("bad input")
    positive = int(y.sum())
    selected = scores >= 0
    tp = int(y[selected].sum())
    fp = int(selected.sum() - tp)
    fn = positive - tp
    tn = n - positive - fp
    k = min(10, n)
    # Stable ties preserve the randomized presentation order.
    top = int(y[np.argsort(-scores, kind="stable")[:k]].sum())
    result = {
        "n": n,
        "positive": positive,
        "rate": positive / n,
        "correct": tp + tn,
        "accuracy": (tp + tn) / n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "top_k": k,
        "top_hits": top,
        "top_rate": top / k,
        "top_gain": top / k - positive / n,
        "majority_correct": max(positive, n - positive),
    }
    if 0 < positive < n:
        result.update(
            auc=float(roc_auc_score(y, scores)),
            ap=float(average_precision_score(y, scores)),
            balanced_accuracy=(tp / positive + tn / (n - positive)) / 2,
            sensitivity=tp / positive,
            specificity=tn / (n - positive),
        )
    if intervals:
        result["ci95"] = {
            **bootstrap(y, scores),
            "accuracy": wilson(tp + tn, n),
            "top_rate": wilson(top, k),
            "rate": wilson(positive, n),
        }
        result["top_random_tail"] = float(hypergeom.sf(top - 1, n, positive, k))
    return result


def utility(y, scores):
    valid = y >= 0
    y = y[valid]
    scores = scores[valid]
    if len(set(y)) != 2:
        raise ValueError("no binary comparison")
    return float(
        0.7 * roc_auc_score(y, scores) + 0.3 * average_precision_score(y, scores)
    )


def compare(y, scores, baseline):
    delta = [
        utility(y, s) - utility(y, b) for s, b in zip(scores, baseline, strict=True)
    ]
    return dict(
        report(y, scores.mean(0)),
        utility=utility(y, scores.mean(0)),
        delta=utility(y, scores.mean(0)) - utility(y, baseline.mean(0)),
        better_repeats=int(sum(diff > 0 for diff in delta)),
    )
