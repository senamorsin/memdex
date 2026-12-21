"""One fixed development-selected blend. The new holdout is internal to this study."""

import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from experiments.quality.context import digest, put
from experiments.quality.humor_data import OUT, prepare, stamps
from experiments.quality.humor_rank import auc, crossfit, predict, reserve, standardize
from experiments.quality.team_models import SEED, _folds

WEIGHTS = {
    "v2": 2.0,
    "ridge_nf4_meaning": 1.3 / 3,
    "ridge_nf4_desc": 1.3 / 3,
    "ridge_bge_caption": 1.3 / 3,
    "trees": 1.0,
    "ridge_prompts": 0.7,
}


def blend(inner, scores):
    """Scale each test vector only by the training memes' out-of-fold predictions."""
    return sum(
        weight * (scores[key] - inner[key].mean()) / max(inner[key].std(), 1e-8)
        for key, weight in WEIGHTS.items()
    )


def held_out(data, fit, test, inner=None):
    if np.intersect1d(fit, test).size:
        raise ValueError("A meme is in both partitions")
    if inner is None:
        inner = crossfit(data, fit)
    scores = predict(data, fit, test)
    scores["blend"] = blend(inner, scores)
    if any(not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Invalid prediction")
    return scores


def oof(data, subset, folds):
    # Refit the scalers for every split, even though the blend itself is fixed.
    out = {}
    counts = np.zeros(len(subset), int)
    for fit, test in folds:
        scores = held_out(data, subset[fit], subset[test])
        for name, value in scores.items():
            out.setdefault(name, np.full(len(subset), np.nan))[test] = value
        counts[test] += 1
    if np.any(counts != 1) or any(not np.isfinite(x).all() for x in out.values()):
        raise ValueError("Incomplete or overlapping folds")
    return out


def compare(answers, scores):
    return {
        "memes": len(answers),
        "votes": int(np.isfinite(answers).sum()),
        "auc": {name: auc(answers, x) for name, x in scores.items()},
        "delta": auc(answers, scores["blend"]) - auc(answers, scores["v2"]),
    }


def bootstrap(answers, scores, samples=5000):
    """Resample whole memes, retaining all their votes and both predictions."""
    idx = np.random.default_rng(SEED).integers(
        len(answers), size=(samples, len(answers))
    )
    rates = np.nanmean(answers, axis=1)
    valid = (rates[idx].max(1) > 0) & (rates[idx].min(1) < 1)
    if not valid.any():
        raise ValueError("Undefined AUC in all resamples")
    a, b = (
        np.array([auc(answers[i], scores[key][i]) for i in idx[valid]])
        for key in ("v2", "blend")
    )
    return {
        "sampled": samples,
        "valid": int(valid.sum()),
        "ci95": {
            name: np.quantile(values, [0.025, 0.975]).tolist()
            for name, values in (("v2", a), ("blend", b), ("delta", b - a))
        },
    }


def personalized(answers, baseline, folds):
    """Secondary task with a known viewer. Never used in the public ranking."""
    meme, person = np.where(np.isfinite(answers))
    one_hot = np.eye(answers.shape[1])[person]
    y = answers[meme, person]
    weight = 1 / np.bincount(meme)[meme]
    prediction = np.full(len(y), np.nan)
    for fit, test in folds:
        if np.intersect1d(fit, test).size:
            raise ValueError("A meme is in both partitions")
        z = standardize(baseline, fit)[meme, None]
        x = np.column_stack((z, one_hot, z * one_hot))
        train, valid = np.isin(meme, fit), np.isin(meme, test)
        model = LogisticRegression(alpha=0.5).fit(x[train], y[train])
        prediction[valid] = model.decision_function(x[valid])
    result = {}
    for key, x in (("v2", baseline[meme]), ("known_viewer", prediction)):
        within = [
            roc_auc_score(y[person == j], x[person == j]) for j in np.unique(person)
        ]
        result[key] = {
            "pooled": float(roc_auc_score(y, x, sample_weight=weight)),
            "mean_within_viewer": float(np.mean(within)),
        }
    return result


def run():
    data = prepare()
    answers = data[0]
    dev, test = reserve(answers)
    rates = np.nanmean(answers, axis=1)
    development = oof(data, dev, _folds(rates[dev]))
    # Component OOF scores from development suffice to scale the holdout.
    reserved = held_out(data, dev, test, development)
    folds = _folds(rates)
    all_scores = oof(data, np.arange(len(answers)), folds)
    result = {
        "inputs": stamps(),
        "seed": SEED,
        "weights": WEIGHTS,
        "development": compare(answers[dev], development),
        "holdout": {
            **compare(answers[test], reserved),
            "bootstrap": bootstrap(answers[test], reserved),
        },
        "exploratory_oof": compare(answers, all_scores),
        "personalized_oof": personalized(answers, all_scores["v2"], folds),
    }
    path = OUT / "ranking.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez(
        temp,
        **all_scores,
        baseline=all_scores["v2"],
        dev=dev,
        test=test,
        dev_blend=development["blend"],
        test_blend=reserved["blend"],
    )
    temp.replace(path)
    result["predictions_sha256"] = digest(path)
    put(OUT / "ranking.json", result)
    for key in ("development", "holdout", "exploratory_oof"):
        row = result[key]
        print(key, row["memes"], row["auc"]["v2"], row["auc"]["blend"], row["delta"])
    print(result["holdout"]["bootstrap"])
    print(result["personalized_oof"])


if __name__ == "__main__":
    os.umask(0o077)
    run()
