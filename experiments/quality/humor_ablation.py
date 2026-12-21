"""Would withholding some training answers improve prediction for all five raters?"""

import os
from collections import Counter
from itertools import combinations

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

from experiments.quality.context import BASE, digest, indexed, put, read
from experiments.quality.humor_data import OUT, SNAPSHOT, study
from experiments.quality.humor_rank import auc, center, kernel_predict, standardize
from experiments.quality.team_models import SEED, _folds

DROPS = [d for n in range(3) for d in combinations(range(5), n)]
MODELS = ("image", "prior_joint")


def inputs(ids):
    table = pq.read_table(BASE / "indexed.parquet", columns=["sha256", "id"])
    by_hash = {row["sha256"]: row["id"] for row in table.to_pylist()}
    keys = [by_hash[k] for k in ids]
    image = indexed("mistral_image", keys).astype(float)
    joint = (image @ image.T) / 2
    for name in ("bge_ocr", "nf4_ocr", "bge_meaning", "nf4_meaning"):
        x = indexed(name, keys).astype(float)
        joint += (x @ x.T) / 8
    return csr_matrix(image.astype(np.float32)), joint


def predict(data, fit, test, drop, *, importance=None):
    answers, baseline, image, joint = data
    retained = [i for i in range(answers.shape[1]) if i not in drop]
    rows = answers[np.ix_(fit, retained)]
    valid = np.isfinite(rows).any(axis=1)
    fit, seen = fit[valid], rows[valid]
    meme, person = np.where(np.isfinite(seen))
    if importance is None:
        importance = np.ones(answers.shape[1])
    importance = importance[retained][person]
    weights = importance / np.bincount(meme, weights=importance)[meme]
    model = LogisticRegression(alpha=0.5, max_iter=300, tol=1e-6)
    model.fit(image[fit[meme]], seen[meme, person].astype(int), sample_weight=weights)

    # Refit the same v2 residual model as in humor_rank on the retained votes.
    z = standardize(baseline, fit)
    shift = np.nanmean(seen, axis=0) - np.nanmean(seen)
    adjusted = np.bincount(meme, weights=(seen[meme, person] - shift[person]) * weights)
    residual = adjusted - 0.08 * z[fit]
    correction = kernel_predict(center(joint, fit), fit, test, residual, 16)
    return np.array([model.decision_function(image[test]), z[test] + correction / 0.08])


def crossfit(data, subset, nested=True):
    # Every candidate gets exactly the same validation targets, even if a
    # participant was the sole rater of a held-out meme.
    answers = data[0][subset]
    out = np.full((len(MODELS), len(DROPS), len(subset)), np.nan)
    selected = np.full((len(MODELS), len(subset)), np.nan)
    choices = [[] for _ in MODELS]
    for fit, test in _folds(np.nanmean(answers, axis=1)):
        if np.intersect1d(subset[fit], subset[test]).size:
            raise ValueError("Overlapping train and validation groups")
        for j, drop in enumerate(DROPS):
            out[:, j, test] = predict(data, subset[fit], subset[test], drop)
        if nested:
            inner, _, _ = crossfit(data, subset[fit], nested=False)
            for m, preds in enumerate(inner):
                best = int(np.argmax([auc(answers[fit], x) for x in preds]))
                selected[m, test] = out[m, best, test]
                choices[m].append(best)
    if not np.isfinite(out).all() or (nested and not np.isfinite(selected).all()):
        raise ValueError("Incomplete cross-validation")
    return out, selected, choices


def contrast(answers, scores, samples=3000):
    """Paired bootstrap of fixed out-of-fold predictions, one row per meme."""
    rates = np.nanmean(answers, axis=1)
    n = len(answers)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=samples)
    estimates = []
    for x in scores:
        # Keep ties together in every sample, including repeated bootstrap rows.
        _, inverse = np.unique(x, return_inverse=True)
        pos = np.array([np.bincount(inverse, weights=c * rates) for c in counts])
        neg = np.array([np.bincount(inverse, weights=c * (1 - rates)) for c in counts])
        estimates.append(
            (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))
        )
    estimates = np.array(estimates)
    delta = estimates - estimates[0]
    return np.quantile(delta, [0.025, 0.975], axis=1).T.tolist()


def describe(answers, scores, selected, choices):
    names = [",".join(str(p + 1) for p in d) or "none" for d in DROPS]
    matrix = np.vstack((scores, selected))
    values = [auc(answers, x) for x in matrix]
    ci = contrast(answers, matrix)
    candidates = {}
    for i, key in enumerate([*names, "selected"]):
        candidates[key] = {
            "auc": values[i],
            "delta": values[i] - values[0],
            "ci95": ci[i],
        }
    return {
        "held_out_choice_counts": dict(Counter(names[j] for j in choices)),
        "training_exclusions": candidates,
    }


def run():
    ids, answers, v2 = study()
    data = answers, v2, *inputs(ids)
    scores, selected, choices = crossfit(data, np.arange(len(answers)))
    results = {
        m: describe(answers, scores[j], selected[j], choices[j])
        for j, m in enumerate(MODELS)
    }
    baseline = read(OUT / "ranking.json")
    if baseline["inputs"][SNAPSHOT.name] != digest(SNAPSHOT):
        raise ValueError("Wrong baseline study")
    refs = [
        read(SNAPSHOT.with_name("summary.json"))["evaluation"]["models"]["mistral"][
            "auc"
        ],
        baseline["exploratory_oof"]["auc"]["prior_joint"],
    ]
    for name, ref in zip(MODELS, refs, strict=True):
        if not np.isclose(
            results[name]["training_exclusions"]["none"]["auc"], ref, atol=1e-6
        ):
            raise ValueError("All-voter baseline was not reproduced")
    put(
        OUT / "ablation.json",
        {
            "source": digest(SNAPSHOT),
            "memes": len(ids),
            "votes": int(np.isfinite(answers).sum()),
            "seed": SEED,
            "models": results,
        },
    )
    for name, result in results.items():
        print(name, result["held_out_choice_counts"])
        for k, r in result["training_exclusions"].items():
            print(k, round(r["auc"], 4), [round(x, 4) for x in r["ci95"]])


if __name__ == "__main__":
    os.umask(0o077)
    run()
