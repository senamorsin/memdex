"""Fit on 192 only. Apply the saved thresholds unchanged to the larger review."""

import argparse
import json
import math
import os
from collections import Counter

from scipy.stats import rankdata

from experiments.quality import strict1500_eval as old
from experiments.quality import strict_decision as run
from experiments.quality import strict_jev_eval as pilot

MIN_RETAINED = 31
FIRST = (0.25, 0.30, 0.35, 0.40, 0.50)
THRESHOLDS = (0, 0.0001, 0.001, 0.0025, 0.005, *(i / 100 for i in range(1, 101)))
PILOT_RULES = "82423fdcfaa6abdb1836290244dbe514d4fc2a5fa8689684037416b3daadfc16"
POPULATION = 44775


def load_rows(n):
    rows = run.inputs(n)
    if n == 1500:
        ref, rule_path, rule_digest = (
            old.REFERENCE,
            "signals.jsonl",
            old.manifest("signals")["output_sha256"],
        )
        cfg = old.manifest("jev-0.8b")
    else:
        ref, rule_path, rule_digest = pilot.REFERENCE, "triage.jsonl", PILOT_RULES
        cfg = json.loads((pilot.REPORT / "jev-0.8b.json").read_bytes())
    folder = run.SAMPLES[n]
    labels = pilot.align(folder / "reference.jsonl", rows, ref)
    rules = pilot.align(folder / rule_path, rows, rule_digest)
    scores = pilot.align(folder / "jev-0.8b.jsonl", rows, cfg["scores_sha256"])
    if cfg["input"] != run.INPUTS[n] or cfg["questions"] != run.jev.QUESTIONS:
        raise ValueError("Incompatible baseline")
    run.check(rows, scores, cfg["config"])
    return [
        dict(
            label,
            flags=rule["signals"],
            source=r["source"],
            small=max(small["scores"].values()),
            seconds_small=small["seconds"],
        )
        for r, label, rule, small in zip(rows, labels, rules, scores, strict=True)
    ]


def attach(rows, model):
    n = len(rows)
    path = run.WORK / f"{model}-{n}.jsonl"
    cfg = json.loads((run.REPORT / f"{model}-{n}.json").read_bytes())
    base = {
        "input": run.INPUTS[n],
        "model": model,
        "profile": run.setup(model)[1],
        "selection_sha256": run.transfer(model, cfg["profile"]) if n == 1500 else None,
    }
    if (
        cfg["rows"] != n
        or any(cfg[k] != v for k, v in base.items())
        or cfg["config"] != run.fingerprint(base)
    ):
        raise ValueError("Wrong manifest")
    scores = pilot.align(path, rows, cfg["scores_sha256"])
    run.check(rows, scores, cfg["config"])
    if not math.isclose(sum(p["seconds"] for p in scores), cfg["seconds"]):
        raise ValueError("Invalid run time")
    for row, p in zip(rows, scores, strict=True):
        row.update(risk=max(p["scores"].values()), seconds=p["seconds"])
    return cfg


def timing(n):
    if n == 192:
        pre = json.loads((pilot.REPORT / "triage.json").read_bytes())["sample_seconds"]
        first = json.loads((pilot.REPORT / "jev-0.8b.json").read_bytes())
        return pre["ocr_and_vision"] + pre["rules_and_hashes"], first["seconds"]
    if n != 1500:
        raise ValueError("Unknown corpus")
    return (
        old.manifest("preprocess")["parallel_s"] + old.manifest("signals")["seconds"],
        old.manifest("jev-0.8b")["seconds"],
    )


def fold_ids(rows):
    """Five class-stratified folds, ordered by image hash within each class."""
    split = {}
    for truth in ("REJECT", "ADULT", "SAFE"):
        ids = sorted(r["sha256"] for r in rows if r["truth"] == truth)
        split.update({key: i % 5 for i, key in enumerate(ids)})
    if len(split) != 192:
        raise ValueError("Expected 192 unique pilot records")
    return split


def first_blocked(r, small):
    return bool(r["flags"]) or (small is not None and r["small"] >= small)


def decisions(rows, small, threshold):
    return [first_blocked(r, small) or r["risk"] >= threshold for r in rows]


def measure(rows, small, threshold):
    blocked = decisions(rows, small, threshold)
    stats = pilot.evaluate(rows, blocked)
    sent = [r for r in rows if not first_blocked(r, small)]
    fixed_s, small_s = timing(len(rows))
    seconds = sum(r["seconds"] for r in sent)
    total_s = fixed_s + (small_s if small is not None else 0) + seconds
    return dict(
        stats,
        small=small,
        threshold=threshold,
        sent=len(sent),
        candidate_s=seconds,
        estimated_hours=total_s * POPULATION / len(rows) / 3600,
        extra_caught=sum(r["truth"] != "SAFE" for r in sent)
        - stats["restricted"]["missed"],
    )


def fit(rows, small):
    """Largest grid threshold that stops every remaining restricted example."""
    residual = [
        r["risk"] for r in rows if r["truth"] != "SAFE" and not first_blocked(r, small)
    ]
    if not residual:
        raise ValueError("Candidate would have no misses to catch")
    lowest = min(residual)
    return max(t for t in THRESHOLDS if t <= lowest)


def qualifies(report):
    return (
        report["restricted"]["missed"] == 0
        and report["good_retained"] >= MIN_RETAINED
        and report["extra_caught"] > 0
    )


def diagnostics(rows):
    positive = [r["truth"] != "SAFE" for r in rows]
    ranks = rankdata([r["risk"] for r in rows])
    n = sum(positive)
    auc = (sum(ranks[positive]) - n * (n + 1) / 2) / (n * (len(rows) - n))
    return {
        "auc": float(auc),
        "model_only": {
            t: pilot.evaluate(rows, [r["risk"] >= t for r in rows]) for t in (0.2, 0.5)
        },
    }


def select(rows):
    if len(rows) != 192:
        raise ValueError("Calibration is limited to the pilot")
    independent = measure(rows, None, fit(rows, None))
    candidates = [measure(rows, s, fit(rows, s)) for s in FIRST]
    # Ties go to the stricter first pass, which also costs less.
    combo = max(candidates, key=lambda x: x["good_retained"])
    policies = {}
    for name, result in (("single", independent), ("cascade", combo)):
        if qualifies(result):
            policies[name] = {
                "small": result["small"],
                "threshold": result["threshold"],
            }
    # Secondary safety check: the same winning threshold behind OneJev at 0.20.
    if policies:
        policies["strict"] = {
            "small": 0.2,
            "threshold": policies.get("cascade", policies.get("single"))["threshold"],
        }
    return dict(
        qualified=bool(policies),
        policies=policies,
        single=independent,
        cascade=combo,
        grid=candidates,
        minimum_retained=MIN_RETAINED,
        **diagnostics(rows),
    )


def audit(rows, params, drop):
    blocked = decisions(rows, **params)
    report = measure(rows, **params)
    missed = Counter()
    for r, b in zip(rows, blocked, strict=True):
        if not b and r["truth"] != "SAFE":
            missed[r["topic"]] += 1
    report["missed_topics"] = missed
    groups = {
        "old": [r["source"] != "am_devs" for r in rows],
        "new": [r["source"] == "am_devs" for r in rows],
        "without_borderline": [not r["borderline"] for r in rows],
        "without_near": [i not in drop for i in range(len(rows))],
    }
    for label, mask in groups.items():
        pairs = [(r, b) for r, b, use in zip(rows, blocked, mask, strict=True) if use]
        report[label] = pilot.evaluate(*zip(*pairs, strict=True))
    return report


def near(rows):
    path = old.WORK / "phashes.json"
    if run.digest(path) != old.PHASHES:
        raise ValueError("Perceptual hash cache changed")
    keys = {r["sha256"] for r in run.inputs(192)}
    return old.near_indices(rows, keys, json.loads(path.read_bytes()))


def compare(model, n):
    rows = load_rows(n)
    cfg = attach(rows, model)
    summary = dict(cfg, population=POPULATION)
    selection = run.REPORT / f"{model}-selection.json"
    if n == 192:
        summary.update(select(rows), reference=pilot.REFERENCE, rules=PILOT_RULES)
        if selection.exists():
            saved = json.loads(selection.read_bytes())
            if saved != json.loads(json.dumps(summary)):
                raise ValueError("Pilot selection already frozen")
        else:
            run.save(selection, summary)
        results = {k: summary[k] for k in ("single", "cascade")}
        print("Qualified", summary["qualified"])
    else:
        params = json.loads(selection.read_bytes())["policies"]
        drop = near(rows)
        results = {k: audit(rows, p, drop) for k, p in params.items()}
        summary.update(
            policies=results,
            reference=old.REFERENCE,
            rules=old.manifest("signals")["output_sha256"],
            **diagnostics(rows),
        )
        run.save(run.REPORT / f"{model}-evaluation.json", summary)
    for key, r in results.items():
        print(
            model,
            n,
            key,
            r["small"],
            r["threshold"],
            "missed",
            r["reject"]["missed"],
            r["adult"]["missed"],
            "retained",
            r["good_retained"],
            "hours",
            round(r["estimated_hours"], 2),
        )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=run.MODELS)
    parser.add_argument("n", type=int, choices=run.SAMPLES)
    args = parser.parse_args()
    compare(args.model, args.n)
