"""Change only training vote weights. Keep the same memes and original scoring rule."""

import os

import numpy as np
from sklearn.model_selection import StratifiedKFold

from experiments.quality import humor_ablation as ab
from experiments.quality.context import digest, put, read
from experiments.quality.humor_data import OUT, SNAPSHOT, study
from experiments.quality.humor_rank import auc, center, kernel_predict
from experiments.quality.team_models import SEED, _folds

FLOOR = 0.05
MODELS = (*ab.MODELS, "ridge_joint")
SCHEMES = ("equal", "agreement", "kappa")


def weights(answers):
    """Average each rater's four pair agreements on fully shared training items."""
    shared = answers[np.isfinite(answers).all(1)]
    n = answers.shape[1]
    uniform = np.full(n, 1 / n)
    if len(shared) < 2:
        return {key: uniform for key in SCHEMES}
    same = (shared[:, :, None] == shared[:, None, :]).mean(0)
    p = shared.mean(0)
    chance = np.outer(p, p) + np.outer(1 - p, 1 - p)
    kappa = np.divide(
        same - chance, 1 - chance, out=np.zeros_like(same), where=chance < 1
    )

    def off_diagonal(mat):
        return (mat.sum(1) - mat.diagonal()) / (n - 1)

    raw = off_diagonal(same)
    positive = FLOOR + np.maximum(off_diagonal(kappa), 0)
    return {
        "equal": uniform,
        "agreement": raw / raw.sum() if raw.min() > 0 else uniform,
        "kappa": positive / positive.sum(),
    }


def targets(answers, importance):
    """Renormalize per meme over the voters present, leaving singletons unchanged."""
    return np.nansum(answers * importance, axis=1) / (np.isfinite(answers) @ importance)


def crossfit(data, folds):
    answers, _, _, joint = data
    out = np.full((len(MODELS), len(SCHEMES), len(answers)), np.nan)
    counts = np.zeros(len(answers), int)
    for fit, test in folds:
        if np.intersect1d(fit, test).size:
            raise ValueError("Leaked test item")
        importance = weights(answers[fit])
        kernel = center(joint, fit)
        for j, key in enumerate(SCHEMES):
            out[:2, j, test] = ab.predict(
                data, fit, test, (), importance=importance[key]
            )
            y = targets(answers[fit], importance[key])
            out[2, j, test] = kernel_predict(kernel, fit, test, y, 4)
        counts[test] += 1
    if np.any(counts != 1) or not np.isfinite(out).all():
        raise ValueError("Incomplete cross-validation")
    return out


def evaluate(data, repeats=10):
    answers = data[0]
    means = np.nanmean(answers, axis=1)
    original = crossfit(data, _folds(means))
    metrics = {m: {} for m in MODELS}
    runs = []
    for i in range(repeats):
        if i == 0:
            preds = original
        else:
            cv = StratifiedKFold(5, shuffle=True, random_state=SEED + i)
            preds = crossfit(data, cv.split(means, means >= 0.5))
        runs.append([[auc(answers, v) for v in methods] for methods in preds])
    runs = np.asarray(runs)
    for i, name in enumerate(MODELS):
        intervals = ab.contrast(answers, original[i])
        for j, key in enumerate(SCHEMES):
            metric = runs[:, i, j]
            diff = metric - runs[:, i, 0]
            metrics[name][key] = {
                "auc": float(metric[0]),
                "delta": float(diff[0]),
                "ci95": intervals[j],
                "mean_auc": float(metric.mean()),
                "wins": int((diff > 0).sum()),
            }
    # For interpretation only. These descriptive weights never enter crossfit.
    full = weights(answers)
    changed = targets(answers, full["kappa"])
    return {
        "source": digest(SNAPSHOT),
        "seed": SEED,
        "repeats": repeats,
        "floor": FLOOR,
        "groups": len(answers),
        "votes": int(np.isfinite(answers).sum()),
        "weights": {k: x.tolist() for k, x in full.items()},
        "changed": int((~np.isclose(means, changed)).sum()),
        "flipped": int(((means >= 0.5) != (changed >= 0.5)).sum()),
        "models": metrics,
    }


def run():
    ids, answers, v2 = study()
    result = evaluate((answers, v2, *ab.inputs(ids)))
    reference = read(OUT / "ranking.json")
    initial = read(SNAPSHOT.with_name("summary.json"))["evaluation"]["models"]
    old = reference["exploratory_oof"]["auc"]
    for name in MODELS:
        expected = initial["mistral"]["auc"] if name == "image" else old[name]
        if not np.isclose(
            result["models"][name]["equal"]["auc"], expected, atol=1e-8, rtol=0
        ):
            raise ValueError("Original model changed")
    put(OUT / "weights.json", result)
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    run()
