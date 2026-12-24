"""Re-run the selected linear models on the same examples with different folds."""

import os
from collections import Counter

import numpy as np

from experiments.quality import fastmod as fm

MODES = (
    "r97",
    "r98",
    "r99",
    "joint98",
    "f1",
    "f1_rules",
    "soft_r97",
    "soft_r98",
    "soft_f1_rules",
)
REPEATS = 5


def repeat(n):
    rows, raw, parts, _ = fm.load(n, fm.FEATURES)
    truth = np.array([r["truth"] for r in rows])
    group = fm.groups(raw)
    veto = np.array([bool(r["flags"]) for r in rows])
    thematic = np.array(
        [bool(set(r["flags"]) - {"ocr", "vision", "similar"}) for r in rows]
    )
    result = {"n": n, "repeats": REPEATS, "models": {}}
    with np.load(fm.WORK / f"oof-{n}.npz") as base:
        if list(base["sha256"]) != [r["sha256"] for r in rows]:
            raise ValueError("Changed sample")
        for name, recipe in fm.LINEAR.items():
            features = fm.linear_features(parts, recipe)
            counts = {mode: np.zeros(n, int) for mode in MODES}
            trials = []
            for run in range(REPEATS):
                seed = fm.SEED + run * 101
                _, masks, _, _ = fm.crossfit(
                    features,
                    truth,
                    group,
                    veto,
                    seed,
                    fm.linear_predict,
                    thematic=thematic,
                )
                trial = {"seed": seed}
                for key in MODES:
                    if not run and not np.array_equal(
                        masks[key], base[name + "_" + key]
                    ):
                        raise ValueError("Changed predictions")
                    counts[key] += ~masks[key]
                    trial[key] = fm.stats(rows, masks[key])
                trials.append(trial)
            result["models"][name] = {
                "trials": trials,
                "miss_frequencies": {
                    key: Counter(tally[truth != "SAFE"].tolist())
                    for key, tally in counts.items()
                },
            }
            print(
                n, name, [t["r98"]["restricted"]["missed"] for t in trials], flush=True
            )
    fm.run.save(fm.REPORT / f"stability-{n}.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    for size in (192, 1500):
        repeat(size)
