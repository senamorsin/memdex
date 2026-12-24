"""Paired false-positive attribution on archived and controlled OneJev scores."""

import os
from collections import Counter

import numpy as np

from experiments.quality import fastmod as fm
from experiments.quality import strict1500_topics as topics
from experiments.quality.jev_targets import QUESTIONS, REPORT, details


def between(base, alt, mask):
    return {
        "both": int((base & alt & mask).sum()),
        "removed": int((base & ~alt & mask).sum()),
        "added": int((~base & alt & mask).sum()),
        "neither": int((~base & ~alt & mask).sum()),
    }


def causes(hits, scores, safe):
    fp = safe & hits.any(axis=1)
    count = hits.sum(axis=1)
    other = hits[:, 2:].any(1)
    return {
        "fp": int(fp.sum()),
        "at_least_one": dict(zip(QUESTIONS, hits[safe].sum(0).tolist(), strict=True)),
        "only_one": dict(
            zip(QUESTIONS, hits[safe & (count == 1)].sum(0).tolist(), strict=True)
        ),
        "number_of_triggers": Counter(count[fp].tolist()),
        "below_half": int((fp & (scores.max(1) < 0.5)).sum()),
        "politics_extremism_only": int((fp & ~other).sum()),
        "politics_extremism_both_only": int((fp & ~other & (count == 2)).sum()),
    }


def audit(n):
    rows, raw, parts, meta = fm.load(n, ["noocr", "direct"])
    if (
        meta["noocr"]["questions"] != fm.jev.QUESTIONS
        or meta["noocr"]["supplied_ocr"]
        or not meta["direct"]["supplied_ocr"]
    ):
        raise ValueError("Invalid comparison")
    blank = np.array([not r["ocr_raw"] for r in raw])
    # Keep stored float64 probabilities for exact ties at a fixed cutoff.
    scores = {"original": parts["scores"][:, :6]}
    for k in ("noocr", "direct"):
        with np.load(fm.WORK / k / f"{n}.npz") as z:
            scores[k] = z["features"].copy()
    if not np.allclose(scores["noocr"][blank], scores["original"][blank], atol=1e-6):
        raise ValueError("Unexpected drift on identical inputs")
    safe = np.array([r["truth"] == "SAFE" for r in rows])
    thematic = parts["meta"][:, 0] > 0
    weak = parts["meta"][:, 2] > 0
    original_rules = np.array([bool(r["flags"]) for r in rows])
    scores["fallback"] = np.where(weak[:, None], scores["noocr"], scores["original"])
    policies = topics.policies()
    limits = {
        "uniform": policies["previous"],
        "six": policies["0.05"],
        "half": dict.fromkeys(QUESTIONS, 0.5),
    }
    report = {
        "n": n,
        "blank": int(blank.sum()),
        "profiles": {},
        "rules": details(rows, original_rules),
        "thematic": details(rows, thematic),
        "times": {k: meta[k]["seconds"] for k in ("noocr", "direct", "scores")},
    }
    for label, cut in limits.items():
        profile = report["profiles"][label] = {"thresholds": cut, "variants": {}}
        thresholds = np.array([cut[k] for k in QUESTIONS])
        base = (scores["original"] >= thresholds).any(1)
        for name, val in scores.items():
            hits = val >= thresholds
            hold = hits.any(1)
            rec = {
                "model": details(rows, hold),
                "thematic": details(rows, hold | thematic),
                "all_rules": details(rows, hold | original_rules),
                "all_good": causes(hits, val, safe),
                "after_thematic": causes(hits, val, safe & ~thematic),
                "median_safe": dict(
                    zip(QUESTIONS, np.median(val[safe], axis=0).tolist(), strict=True)
                ),
                "change": {
                    k: between(base, hold, z)
                    for k, z in [
                        ("safe", safe),
                        ("restricted", ~safe),
                        ("weak_safe", weak & safe),
                        ("weak_restricted", weak & ~safe),
                    ]
                },
            }
            profile["variants"][name] = rec
            print(
                n,
                label,
                name,
                rec["model"]["good_hidden"],
                rec["model"]["restricted"]["missed"],
                rec["thematic"]["good_hidden"],
                rec["thematic"]["restricted"]["missed"],
            )
    fm.run.save(REPORT / f"attribution-{n}.json", report)


if __name__ == "__main__":
    os.umask(0o077)
    REPORT.mkdir(exist_ok=True, parents=True)
    for size in (192, 1500):
        audit(size)
