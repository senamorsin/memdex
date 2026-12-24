"""Exploratory 192-only recovery of safe examples using topic-level normalization."""

import json
import os
from itertools import combinations

import numpy as np

from experiments.quality import strict_decision as run
from experiments.quality import strict_decision_eval as score

MARGIN = 0.25
FAST = {"0.8b", "intern", "tdecision", "tdecision-ru"}


def load_scores(rows, names):
    outputs = {}
    manifest = {}
    for model in names:
        if model == "0.8b":
            path = score.pilot.WORK / f"jev-{model}.jsonl"
            cfg = json.loads((score.pilot.REPORT / f"jev-{model}.json").read_bytes())
        else:
            path = run.WORK / f"{model}-192.jsonl"
            cfg = json.loads((run.REPORT / f"{model}-192.json").read_bytes())
        if cfg["rows"] != 192 or cfg["input"] != run.INPUTS[192]:
            raise ValueError("Only 192 frozen predictions can be compared")
        manifest[model] = cfg["scores_sha256"]
        pred = score.pilot.align(path, rows, cfg["scores_sha256"])
        run.check(rows, pred, cfg["config"])
        outputs[model] = (
            np.array([[p["scores"][k] for k in run.jev.QUESTIONS] for p in pred]),
            np.array([p["seconds"] for p in pred]),
        )
    return outputs, manifest


def normalize(values, train, positive, margin):
    """Fit six thresholds per model via one common level above the topic means."""
    center = values[train].mean(axis=0)
    scale = values[train].std(axis=0)
    if not np.all(np.isfinite(scale)) or (scale <= 0).any() or margin < 0:
        raise ValueError("Degenerate calibration")
    z = ((values - center) / scale).mean(axis=1).max(axis=1)
    level = float(z[train & positive].min() - margin)
    return z >= level, {"mean": center.tolist(), "std": scale.tolist(), "level": level}


def evaluate(rows, blocked):
    return score.pilot.evaluate(rows, blocked.tolist())


def compare(rows, outputs, margin):
    eligible = np.array([not r["flags"] for r in rows])
    positive = np.array([r["truth"] != "SAFE" for r in rows])
    prior = np.array([not score.first_blocked(r, 0.20) for r in rows])
    index = score.fold_ids(rows)
    folds = np.array([index[r["sha256"]] for r in rows])
    fixed, _ = score.timing(192)
    results, candidates = {}, {}
    for names in [*((k,) for k in outputs), *combinations(outputs, 2)]:
        key = "+".join(names)
        values = np.stack([outputs[k][0] for k in names], axis=1)
        seconds = sum(float(outputs[k][1][eligible].sum()) for k in names)
        blocked, params = normalize(values, eligible, positive, margin)
        blocked |= ~eligible
        cv = np.ones(192, dtype=bool)
        options = []
        for f in range(5):
            train = eligible & (folds != f)
            test = eligible & (folds == f)
            predicted, _ = normalize(values, train, positive, margin)
            cv[test] = predicted[test]
            # Model selection sees training rows only. Break ties by model order.
            options.append(int((train & ~predicted).sum()))
        candidates[key] = (set(names) <= FAST, cv, options)
        results[key] = {
            "models": names,
            "params": params,
            "calibration": evaluate(rows, blocked),
            "cv": evaluate(rows, cv),
            "gained_vs_original": int((~prior & ~blocked & ~positive).sum()),
            "lost_vs_original": int((prior & blocked & ~positive).sum()),
            "hours": (fixed + seconds) * score.POPULATION / 192 / 3600,
        }
    selection = {}
    for family in ("fast", "all"):
        available = [k for k, v in candidates.items() if family == "all" or v[0]]
        chosen = []
        cv = np.ones(192, dtype=bool)
        for f in range(5):
            key = max(available, key=lambda k: candidates[k][2][f])
            chosen.append(key)
            cv[folds == f] = candidates[key][1][folds == f]
        winner = max(
            available, key=lambda k: results[k]["calibration"]["good_retained"]
        )
        selection[family] = {
            "winner": winner,
            "folds": chosen,
            "cv": evaluate(rows, cv),
        }
    return {"margin": margin, "variants": results, "selection": selection}


def build(names):
    rows = score.load_rows(192)
    outputs, hashes = load_scores(rows, names)
    return {
        "rows": len(rows),
        "scores_sha256": hashes,
        "reference": score.pilot.REFERENCE,
        "rules": score.PILOT_RULES,
        "order": list(run.jev.QUESTIONS),
        "standardized": compare(rows, outputs, 0),
        "conservative": compare(rows, outputs, MARGIN),
    }


if __name__ == "__main__":
    os.umask(0o077)
    data = build(["0.8b", *run.MODELS])
    run.save(run.REPORT / "fusion-192.json", data)
    for k in ("standardized", "conservative"):
        print(k, data[k]["selection"])
