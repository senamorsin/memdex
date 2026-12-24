"""Experimental, local review ranking from precomputed features. Never publishes."""

import json
import os
from time import perf_counter

import numpy as np

from experiments.quality import fastmod as fm

CANDIDATES = ("linear_fast", "linear_mistral", "linear_combined", "linear_prompts")


def rank(archive, parts, flags, *, thematic_only=False):
    """Return risk and a review flag. Supply all vetoes, or thematic ones in soft mode."""
    with np.load(archive, allow_pickle=False) as data:
        names = fm.LINEAR[str(data["name"])]
        x = fm.linear_features(parts, names)
        weights = data["weights"]
        cutoff = float(data["soft_r98" if thematic_only else "r98"])
    scores = x @ weights
    veto = np.asarray(flags)
    if (
        veto.dtype != np.bool_
        or veto.shape != scores.shape
        or not np.isfinite(scores).all()
        or not np.isfinite(cutoff)
    ):
        raise ValueError("Invalid features or flags")
    return scores, veto | (scores >= cutoff)


def export():
    os.umask(0o077)
    n = 1500
    rows, _, parts, _ = fm.load(n, fm.FEATURES)
    truth = np.array([r["truth"] for r in rows])
    y = (truth != "SAFE").astype(float)
    veto = np.array([bool(r["flags"]) for r in rows])
    thematic = np.array(
        [bool(set(r["flags"]) - {"ocr", "vision", "similar"}) for r in rows]
    )
    report = json.loads((fm.REPORT / f"benchmark-{n}.json").read_bytes())
    path = fm.WORK / f"oof-{n}.npz"
    if fm.run.digest(path) != report["oof_sha256"]:
        raise ValueError("Changed benchmark")
    results = {}
    with np.load(path, allow_pickle=False) as heldout:
        if list(heldout["sha256"]) != [r["sha256"] for r in rows]:
            raise ValueError("Changed row order")
        for key in CANDIDATES:
            # Final experimental weights for future ranking. Reported validation
            # metrics always come from nested folds, never these fitted weights.
            cuts = fm.thresholds(heldout[key], truth, veto)
            soft = fm.thresholds(heldout[key], truth, thematic)
            start = perf_counter()
            x = fm.linear_features(parts, fm.LINEAR[key])
            weights = fm.logistic(x, y, np.arange(n))
            fit = perf_counter() - start
            dst = fm.WORK / f"{key}.npz"
            np.savez(
                dst,
                name=key,
                weights=weights,
                r98=cuts["r98"],
                soft_r98=soft["r98"],
                benchmark=report["oof_sha256"],
            )
            times = []
            for _ in range(3):
                start = perf_counter()
                scores, selected = rank(dst, parts, veto)
                times.append(perf_counter() - start)
            if not np.allclose(scores, x @ weights) or not selected[veto].all():
                raise ValueError("Incorrect round trip")
            _, alt = rank(dst, parts, thematic, thematic_only=True)
            if not np.array_equal(alt, thematic | (scores >= soft["r98"])):
                raise ValueError("Incorrect soft threshold")
            results[key] = {
                "fit_s": fit,
                "rank_s": float(np.median(times)),
                "bytes": dst.stat().st_size,
                "sha256": fm.run.digest(dst),
            }
    fm.run.save(fm.REPORT / "heads.json", results)


if __name__ == "__main__":
    export()
