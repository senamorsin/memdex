"""Score a fixed, independently labeled audit set for both access boundaries."""

import argparse
import json
from pathlib import Path

from scipy.stats import beta

from experiments.quality.strict_sample import WORK


def metric(misses, n):
    if not n:
        return {"positives": 0, "missed": 0, "recall": None, "lower95": None}
    hits = n - misses
    return {
        "positives": n,
        "missed": misses,
        "recall": hits / n,
        "lower95": float(beta.ppf(0.05, hits, misses + 1)) if hits else 0.0,
    }


def score(truth, decisions):
    reference = {r["sha256"]: r["truth"] for r in truth}
    predicted = {r["sha256"]: r["status"] for r in decisions}
    if (
        not reference
        or len(reference) != len(truth)
        or len(predicted) != len(decisions)
    ):
        raise ValueError("Empty or duplicate audit records")
    if reference.keys() != predicted.keys():
        raise ValueError("Expected complete blind review of this fixed set")
    if set(reference.values()) - {"SAFE", "ADULT", "REJECT"} or set(
        predicted.values()
    ) - {"SAFE", "ADULT", "REJECT", "REVIEW"}:
        raise ValueError("Non-final reference or invalid prediction")
    banned = [predicted[k] for k, v in reference.items() if v == "REJECT"]
    restricted = [predicted[k] for k, v in reference.items() if v != "SAFE"]
    good = [predicted[k] for k, v in reference.items() if v == "SAFE"]
    return {
        "blocked_from_catalogue": metric(
            sum(v in {"ADULT", "SAFE"} for v in banned), len(banned)
        ),
        "blocked_from_public": metric(restricted.count("SAFE"), len(restricted)),
        "explicit_rejection": metric(len(banned) - banned.count("REJECT"), len(banned)),
        "retained_safe": good.count("SAFE") / len(good) if good else None,
        "review_rate": list(predicted.values()).count("REVIEW") / len(predicted),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--decisions", type=Path, default=WORK / "triage.jsonl")
    args = parser.parse_args()
    print(
        json.dumps(
            score(
                *[
                    list(map(json.loads, p.read_text().splitlines()))
                    for p in (args.truth, args.decisions)
                ]
            ),
            indent=2,
        )
    )
