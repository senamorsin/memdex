"""Publish aggregate metrics only after all VLM protocols cover the same query memes."""

import os

import numpy as np
from scipy.stats import rankdata

from experiments.quality import humor_vlm
from experiments.quality.after_team import SUMMARY
from experiments.quality.context import digest, put, read
from experiments.quality.humor_data import OUT, stamps, study
from experiments.quality.humor_eval import bootstrap
from experiments.quality.humor_rank import auc


def checked(state, stamp, query):
    scores = state["scores"]
    if state["stamp"] != stamp or set(scores) != {str(j) for j in query}:
        raise ValueError("Wrong few-shot run or incomplete evaluation set")
    values = np.array([scores[str(i)] for i in query], dtype=float)
    if not np.isfinite(values).all() or values.shape != (len(query),):
        raise ValueError("Invalid VLM scores")
    return values


def compare(answers, scores):
    stats = {k: auc(answers, x) for k, x in scores.items()}
    return {
        "memes": len(answers),
        "votes": int(np.isfinite(answers).sum()),
        "auc": stats,
    }


def assess(answers, raw, samples=5000):
    # Fixed reciprocal contributions via mean percentile, no fitting on query ratings.
    mixed = (rankdata(raw["v2"]) + rankdata(raw["five"])) / (2 * len(answers))
    scores = {**raw, "mixed": mixed}
    result = compare(answers, scores)
    for name, baseline in (("five", "v2"), ("five", "zero"), ("mixed", "v2")):
        stats = bootstrap(
            answers, {"v2": scores[baseline], "blend": scores[name]}, samples
        )
        result[name + "_minus_" + baseline] = {
            "delta": result["auc"][name] - result["auc"][baseline],
            "ci95": stats["ci95"]["delta"],
        }
    result["delta_ci95"] = result["five_minus_v2"]["ci95"]
    # Items with a single vote could never have been selected as demonstrations.
    single = np.isfinite(answers).sum(axis=1) == 1
    if single.any() and np.unique(np.nanmean(answers[single], axis=1)).size == 2:
        result["single"] = compare(
            answers[single], {k: v[single] for k, v in scores.items()}
        )
    return result


def rankings():
    summary = read(OUT / "ranking.json")
    if summary["inputs"] != stamps() or summary["predictions_sha256"] != digest(
        OUT / "ranking.npz"
    ):
        raise ValueError("Mismatched ranking run")
    return {
        "methods": len(summary["development"]["auc"]),
        **{
            name: {
                "memes": summary[name]["memes"],
                **{k: summary[name]["auc"][k] for k in ("v2", "blend")},
            }
            for name in ("development", "holdout")
        },
    }


def run():
    ids, answers, v2 = study()
    variants, query = humor_vlm.partitions(answers)
    meta = read(OUT / "vlm_run.json")
    scores = {"v2": v2[query]}
    for name, shots in variants.items():
        stamp = humor_vlm.signature(ids, shots, meta)
        path = OUT / f"vlm_{name}_{stamp}.json"
        scores[name] = checked(read(path), stamp, query)
    group = read(SUMMARY)
    result = {
        "fingerprint": group["fingerprint"],
        "completed_at": group["completed_at"],
        "vlm": assess(answers[query], scores),
        "ranking": rankings(),
    }
    put(OUT / "comparison.json", result)
    print(result["vlm"])


if __name__ == "__main__":
    os.umask(0o077)
    run()
