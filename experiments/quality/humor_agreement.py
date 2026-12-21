"""Agreement and fixed-score sensitivity on the identical fully shared memes."""

import os
from itertools import combinations

import numpy as np
from sklearn.model_selection import KFold

from experiments.quality.context import digest, put
from experiments.quality.humor_data import OUT, SNAPSHOT, study
from experiments.quality.team_models import SEED


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(b, np.nan, dtype=float), where=b > 1e-12)


def describe(values, reference=None):
    """First row is the point estimate, subsequent rows are paired meme resamples."""

    def interval(x):
        valid = x[1:][np.isfinite(x[1:])]
        return np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None

    result = {
        "estimate": float(values[0]) if np.isfinite(values[0]) else None,
        "ci95": interval(values),
    }
    if reference is not None:
        delta = values - reference
        result.update(
            delta=float(delta[0]) if np.isfinite(delta[0]) else None,
            delta_ci95=interval(delta),
        )
    return result


def shared_rates(votes):
    """Per-meme positive share and exact fraction of agreeing unordered pairs."""
    count = votes.shape[1]
    yes = votes.sum(axis=1)
    return yes / count, 1 - 2 * yes * (count - yes) / (count * (count - 1))


def auc(yes, weights, ranks):
    # Midranks use one unit of total mass per meme. Subtract the positive-positive
    # comparisons, whose total including half credit for ties is always P^2 / 2.
    positive = yes * weights
    p = positive.sum(axis=1)
    return ratio((positive * ranks).sum(axis=1) - 0.5 * p**2, p * (1 - p))


def metrics(yes, match, weights, ranks):
    p = (yes * weights).sum(axis=1)
    agreement = (weights * match).sum(axis=1)
    return {
        "agreement": agreement,
        "fleiss": 1 - ratio(1 - agreement, 2 * p * (1 - p)),
        "auc": auc(yes, weights, ranks),
    }


def select_oof(candidates, weights, folds):
    """Re-select on each training split in each bootstrap, including all copies there."""
    rates, matches = (np.stack(block) for block in zip(*candidates, strict=True))
    yes, agreement = np.empty_like(weights), np.empty_like(weights)
    chosen = []
    counts = np.zeros(weights.shape[1], dtype=int)
    for fit, test in folds:
        if np.intersect1d(fit, test).size:
            raise ValueError("Meme in both partitions")
        # No held-out votes, model scores or chance-corrected statistics enter selection.
        best = (weights[:, fit] @ matches[:, fit].T).argmax(axis=1)
        yes[:, test] = rates[best[:, None], test]
        agreement[:, test] = matches[best[:, None], test]
        chosen.append(int(best[0]))
        counts[test] += 1
    if np.any(counts != 1):
        raise ValueError("Invalid held-out partition")
    return yes, agreement, chosen


def evaluate(answers, scores, samples=5000):
    mask = np.isfinite(answers).all(axis=1)
    votes, scores = answers[mask], scores[mask]
    n, m = votes.shape
    if (
        m != 5
        or n < 5
        or not np.isin(votes, [0, 1]).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected complete binary panels of five and finite scores")
    # Row zero uses all observations once. Every panel uses the same resamples.
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=samples)
    weights = np.vstack([np.ones(n), counts]) / n
    ranks = weights @ ((scores[:, None] < scores) + 0.5 * (scores[:, None] == scores))
    base = metrics(*shared_rates(votes), weights, ranks)
    frequencies = np.bincount(votes.sum(1).astype(int), minlength=6)
    result = {
        "memes": n,
        "yes_counts_0_to_5": frequencies.tolist(),
        "unanimous": int(frequencies[0] + frequencies[5]),
        "four_one": int(frequencies[1] + frequencies[4]),
        "three_two": int(frequencies[2] + frequencies[3]),
        "bootstrap": {"draws": samples, "unit": "meme", "seed": SEED},
        "all": {k: describe(x) for k, x in base.items()},
        "pairs": [],
        "viewers": [],
        "omit": [],
        "crossfit": [],
        "scope": (
            "Frozen v2 on identical memes. Removing voters changes the target audience. "
            "Intervals are pointwise, without correction for inspecting multiple panels."
        ),
    }
    margins = weights @ votes
    by_viewer = [[] for _ in range(m)]
    for i, j in combinations(range(m), 2):
        agree = weights @ (votes[:, i] == votes[:, j])
        p, q = margins[:, i], margins[:, j]
        kappa = 1 - ratio(1 - agree, p * (1 - q) + q * (1 - p))
        by_viewer[i].append((agree, kappa))
        by_viewer[j].append((agree, kappa))
        result["pairs"].append(
            {
                "pair": [i + 1, j + 1],
                "agreement": describe(agree),
                "cohen": describe(kappa),
            }
        )
    for i, pairs in enumerate(by_viewer):
        agree, cohen = np.mean(pairs, axis=0)
        personal = auc(votes[:, i], weights, ranks)
        result["viewers"].append(
            {
                "viewer": i + 1,
                "yes": int(votes[:, i].sum()),
                "positive_rate": describe(margins[:, i]),
                "agreement": describe(agree),
                "mean_cohen": describe(cohen),
                "auc": describe(personal),
            }
        )

    def compare(rates, match):
        values = metrics(rates, match, weights, ranks)
        return {k: describe(x, base[k]) for k, x in values.items()}

    folds = list(KFold(5, shuffle=True, random_state=SEED).split(votes))
    for k in (1, 2):
        exclusions = list(combinations(range(m), k))
        labels = [[j + 1 for j in omitted] for omitted in exclusions]
        panels = [shared_rates(np.delete(votes, ids, axis=1)) for ids in exclusions]
        for label, panel in zip(labels, panels, strict=True):
            result["omit"].append({"excluded": label, **compare(*panel)})
        rates, match, chosen = select_oof(panels, weights, folds)
        result["crossfit"].append(
            {
                "excluded_count": k,
                "criterion": "highest retained pair agreement on training memes",
                "excluded_by_fold": [labels[j] for j in chosen],
                **compare(rates, match),
            }
        )
    return result


def run():
    _, answers, fixed = study()
    result = evaluate(answers, fixed)
    result["source"] = digest(SNAPSHOT)
    put(OUT / "agreement.json", result)
    print(result["all"])
    for row in result["crossfit"]:
        print(row)


if __name__ == "__main__":
    os.umask(0o077)
    run()
