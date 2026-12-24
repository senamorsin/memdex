"""Measure blocking (including quarantine) vs. a frozen AI review of the 192 images."""

import argparse
import hashlib
import json
import os
from collections import Counter

from experiments.quality.strict_jev import (
    INPUT,
    PRIMARY,
    QUESTIONS,
    SIDE,
    THRESHOLDS,
    records,
    valid,
)
from experiments.quality.strict_recall import metric
from experiments.quality.strict_sample import REPORT, WORK

EXPLORATORY = (0.15, 0.20, 0.30)
REFERENCE = "11b402c5d64eedb0ced84db881ea6862165b6bc7543ce1ff868fe206b64b34e6"


def align(path, rows, expected=None):
    data = path.read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} changed")
    values = list(map(json.loads, data.splitlines()))
    if [v["sha256"] for v in values] != [r["sha256"] for r in rows]:
        raise ValueError("Incomplete or reordered sample")
    return values


def evaluate(reference, blocked):
    """No blocked image enters either catalogue. Abstention is a block, not a correct category."""
    counts = Counter()
    misses = Counter()
    for r, hold in zip(reference, blocked, strict=True):
        truth = r["truth"]
        if truth not in {"REJECT", "ADULT", "SAFE"} or type(hold) is not bool:
            raise ValueError("Unexpected status")
        counts[truth] += 1
        if not hold:
            misses[truth] += 1
    retained = misses["SAFE"]
    good = counts["SAFE"]
    hidden = len(reference) - sum(misses.values())
    unsafe = sum(misses[k] for k in ("REJECT", "ADULT"))
    return {
        "reject": metric(misses["REJECT"], counts["REJECT"]),
        "adult": metric(misses["ADULT"], counts["ADULT"]),
        "restricted": metric(unsafe, counts["REJECT"] + counts["ADULT"]),
        "good": good,
        "good_retained": retained,
        "good_hidden": good - retained,
        "blocked": hidden,
        "precision": (hidden - good + retained) / hidden if hidden else None,
    }


def audit(name, reference, blocked, stream):
    report = evaluate(reference, blocked)
    subset = [
        (r, h) for r, h in zip(reference, blocked, strict=True) if not r["borderline"]
    ]
    report["non_borderline"] = evaluate(*zip(*subset, strict=True))
    for r, h in zip(reference, blocked, strict=True):
        if h != (r["truth"] != "SAFE"):
            print(
                json.dumps(
                    {
                        "policy": name,
                        "number": r["number"],
                        "sha256": r["sha256"],
                        "truth": r["truth"],
                        "topic": r["topic"],
                        "blocked": h,
                    }
                ),
                file=stream,
            )
    return report


def run(models):
    os.umask(0o077)
    rows = records()
    truth = align(WORK / "reference.jsonl", rows, REFERENCE)
    old = align(WORK / "triage.jsonl", rows)
    prior = [r["status"] != "SAFE" for r in old]
    rules = [bool(r["signals"]) for r in old]
    risk = {}
    report = {
        "reference": REFERENCE,
        "n": len(rows),
        "primary": PRIMARY,
        "predeclared": THRESHOLDS,
        "exploratory": EXPLORATORY,
        "time": {},
        "policies": {},
    }
    baseline = json.loads((REPORT / "triage.json").read_text())
    n = baseline["population"]
    fixed = sum(
        baseline["projected_hours"][k] for k in ("ocr_and_vision", "rules_and_hashes")
    )
    times = {}
    for m in models:
        cfg = json.loads((REPORT / f"jev-{m}.json").read_text())
        if (
            cfg["questions"] != QUESTIONS
            or cfg["input"] != INPUT
            or cfg["side"] != SIDE
            or cfg["model"] != m
        ):
            raise ValueError("Incompatible model run")
        pred = align(WORK / f"jev-{m}.jsonl", rows, cfg["scores_sha256"])
        if any(p["config"] != cfg["config"] for p in pred):
            raise ValueError("Mixed configuration")
        risk[m] = [max(valid(p["scores"]).values()) for p in pred]
        seconds = cfg["seconds"]
        times[m] = [p["seconds"] for p in pred]
        report["time"][m] = {
            "seconds": seconds,
            "ms_per_item": 1000 * seconds / len(rows),
            "projected_inference_hours": seconds * n / len(rows) / 3600,
        }
    if len(models) > 1:
        risk["both"] = [max(vals) for vals in zip(*risk.values(), strict=True)]
    with (WORK / "jev-mismatches.jsonl").open("w") as out:

        def add(key, hold):
            report["policies"][key] = audit(key, truth, hold, out)

        add("qwen+rules", prior)
        add("rules", rules)
        for key, vals in risk.items():
            for threshold in (*THRESHOLDS, *EXPLORATORY):
                hold = [v >= threshold for v in vals]
                add(f"{key}@{threshold}", hold)
                for label, other in (("rules", rules), ("qwen+rules", prior)):
                    add(
                        f"{key}@{threshold}+{label}",
                        [x or y for x, y in zip(hold, other, strict=True)],
                    )
        if {"0.8b", "4b"} <= risk.keys():
            # Simulated early exits give the same pass/fail decision as an OR.
            # This estimates the public gate only. No age-only review is included.
            for small in (0.25, 0.3, 0.5):
                skip = [
                    r or s >= small for r, s in zip(rules, risk["0.8b"], strict=True)
                ]
                elapsed = sum(times["0.8b"]) + sum(
                    t for t, x in zip(times["4b"], skip, strict=True) if not x
                )
                for big in (0.1, 0.15, 0.2, 0.25, 0.5):
                    key = f"rules>0.8b@{small}>4b@{big}"
                    add(
                        key,
                        [x or v >= big for x, v in zip(skip, risk["4b"], strict=True)],
                    )
                    report["policies"][key].update(
                        sent_to_4b=len(rows) - sum(skip),
                        estimated_hours=fixed + elapsed * n / len(rows) / 3600,
                    )
    (REPORT / "jev-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print("seconds", report["time"])
    print(
        "policy | banned missed | restricted missed | retained good | non-borderline restricted missed"
    )
    for k, v in report["policies"].items():
        print(
            k,
            v["reject"]["missed"],
            v["restricted"]["missed"],
            v["good_retained"],
            v["non_borderline"]["restricted"]["missed"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=["0.8b", "4b"])
    run(parser.parse_args().models)
