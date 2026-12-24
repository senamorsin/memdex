"""Audit the fixed 1,500-image gate. Never publish images or edit the catalogue."""

import json
import math
import os
from collections import Counter
from pathlib import Path

from experiments.quality import strict1500_big as big
from experiments.quality.strict1500_sample import OLD, REPORT, WORK
from experiments.quality.strict1500_small import COUNT, digest
from experiments.quality.strict_jev import QUESTIONS, SIDE, valid
from experiments.quality.strict_jev_eval import align, evaluate
from experiments.quality.strict_recall import metric

REFERENCE = "d97e2d9651b1be952fd9b96cc7cc06e1e8958a34d00d612058f642265b2c1c8e"
PHASHES = "ee86f1fba445cf89c3595305e0e423a775d333675cd11cb3af5fe8dc16f56aec"


def manifest(name):
    return json.loads((REPORT / f"{name}.json").read_bytes())


def predictions(model, rows, input_hash):
    cfg = manifest(f"jev-{model}")
    out = align(WORK / f"jev-{model}.jsonl", rows, cfg["scores_sha256"])
    if (
        cfg["model"] != model
        or cfg["side"] != SIDE
        or cfg["input"] != input_hash
        or cfg["questions"] != QUESTIONS
        or cfg["rows"] != len(rows)
        or any(
            p["config"] != cfg["config"]
            or not math.isfinite(p["seconds"])
            or p["seconds"] < 0
            for p in out
        )
        or not math.isclose(sum(p["seconds"] for p in out), cfg["seconds"])
    ):
        raise ValueError(f"Invalid {model} metadata or mixed runs")
    return {p["sha256"]: (max(valid(p["scores"]).values()), p["seconds"]) for p in out}


def records():
    rows, input_hash = big.load()
    sig = manifest("signals")
    ref = manifest("reference")
    sample = manifest("sample")
    second = manifest("jev-4b")
    if (
        ref["sha256"] != REFERENCE
        or sample["sha256"] != ref["sample_sha256"]
        or sample["primary"] != {"small": 0.30, "big": 0.20}
        or sample["secondary"] != {"small": 0.25, "big": 0.20}
        or sig["input"] != input_hash
        or sig["rows"] != COUNT
        or second["signals_sha256"] != sig["output_sha256"]
        or second["small_threshold"] != sample["primary"]["small"]
        or second["small_sha256"] != manifest("jev-0.8b")["scores_sha256"]
    ):
        raise ValueError("Wrong manifests for this experiment")
    reference = align(WORK / "reference.jsonl", rows, REFERENCE)
    if Counter(r["truth"] for r in reference) != ref["counts"] or [
        r["number"] for r in reference
    ] != list(range(1, COUNT + 1)):
        raise ValueError("Wrong reference counts or identifiers")
    flags = align(WORK / "signals.jsonl", rows, sig["output_sha256"])
    eligible, _ = big.shortlist(rows, input_hash, flags)
    small = predictions("0.8b", rows, input_hash)
    large = predictions("4b", eligible, input_hash)
    data = []
    for sample_row, label, rule in zip(rows, reference, flags, strict=True):
        key = label["sha256"]
        score, secs = large.get(key, (None, 0))
        data.append(
            dict(
                label,
                source=sample_row["source"],
                flags=rule["signals"],
                small=small[key][0],
                big=score,
                seconds4b=secs,
            )
        )
    return data


def stage(row, small=None, big=None):
    if row["flags"]:
        return "rules"
    if small is not None and row["small"] >= small:
        return "0.8b"
    if big is not None:
        if row["big"] is None:
            raise ValueError("Cannot infer outcome outside the measured 4B subset")
        if row["big"] >= big:
            return "4b"
    return "pass"


def audit(rows, **thresholds):
    stages = [stage(r, **thresholds) for r in rows]
    metrics = evaluate(rows, [s != "pass" for s in stages])
    metrics["n"] = len(rows)
    metrics["passed"] = stages.count("pass")
    metrics["by_stage"] = {
        key: Counter(r["truth"] for r, s in zip(rows, stages, strict=True) if s == key)
        for key in ("rules", "0.8b", "4b", "pass")
    }
    if "big" in thresholds:
        run = [r for r, s in zip(rows, stages, strict=True) if s in ("4b", "pass")]
        metrics.update(sent_to_4b=len(run), seconds4b=sum(r["seconds4b"] for r in run))
    return metrics


def near_indices(rows, old, hashes, radius=8):
    """Exclude any pilot neighbours and later lookalikes for a sensitivity check."""
    keys = [r["sha256"] for r in rows]
    if set(keys).intersection(old) or set(keys).union(old) != hashes.keys():
        raise ValueError("Invalid sample overlap or perceptual hash manifest")
    previous = [hashes[key] for key in old]
    seen = []
    drop = set()
    for i, key in enumerate(keys):
        h = hashes[key]
        if any((h ^ other).bit_count() <= radius for other in previous + seen):
            drop.add(i)
        seen.append(h)
    return drop


def topics(rows, thresholds):
    totals = Counter()
    missed = Counter()
    for r in rows:
        if r["truth"] == "SAFE":
            continue
        totals[r["topic"]] += 1
        if stage(r, **thresholds) == "pass":
            missed[r["topic"]] += 1
    return {k: metric(missed[k], n) for k, n in totals.most_common()}


def report(rows):
    sample = manifest("sample")
    old = {r["sha256"] for r in big.read_rows(OLD / "sample.jsonl")}
    if len(old) != 192 or digest(WORK / "phashes.json") != PHASHES:
        raise ValueError("Check pilot sample and hash cache")
    hashes = json.loads((WORK / "phashes.json").read_bytes())
    drop = near_indices(rows, old, hashes)
    primary = sample["primary"]
    policies = {
        "rules": {},
        "first": {"small": primary["small"]},
        "primary": primary,
        "secondary": sample["secondary"],
        "small_only_020_with_rules": {"small": 0.20},
    }
    report = {
        "sample_sha256": sample["sha256"],
        "reference_sha256": REFERENCE,
        "scores_sha256": {
            name: manifest(name)["scores_sha256"] for name in ("jev-0.8b", "jev-4b")
        },
        "phashes_sha256": PHASHES,
        "population": sum(sample["population"].values()),
        "primary": primary,
        "secondary": sample["secondary"],
        "flags": Counter(f for r in rows for f in r["flags"]),
        "by_topic": topics(rows, primary),
        "by_source": {
            k: audit([r for r in rows if r["source"] == k], **primary)
            for k in sample["sample"]
        },
        "old_catalogue": audit(
            [r for r in rows if r["source"] != "am_devs"], **primary
        ),
        "without_borderline": audit(
            [r for r in rows if not r["borderline"]], **primary
        ),
        "without_near": audit(
            [r for i, r in enumerate(rows) if i not in drop], **primary
        ),
        "without_borderline_by_topic": topics(
            [r for r in rows if not r["borderline"]], primary
        ),
    }
    fixed = manifest("preprocess")["parallel_s"] + manifest("signals")["seconds"]
    first = manifest("jev-0.8b")["seconds"]

    def result(params):
        stats = audit(rows, **params)
        seconds = (
            fixed + (first if "small" in params else 0) + stats.get("seconds4b", 0)
        )
        stats["projected_hours"] = seconds * report["population"] / len(rows) / 3600
        return {**params, **stats}

    report["policies"] = {k: result(v) for k, v in policies.items()}
    report["exploratory"] = [
        result(params)
        for t in (0.30, 0.275, 0.25, 0.225, 0.20, 0.175, 0.15)
        for params in (
            {"small": t},
            *({"small": t, "big": u} for u in (0.20, 0.175, 0.15, 0.125, 0.10)),
        )
    ]
    return report


def render_html(stats):
    template = Path(__file__).with_name("strict1500_report.html").read_text()
    payload = json.dumps(stats, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__STATS__", payload)


def run():
    os.umask(0o077)
    rows = records()
    stats = report(rows)
    big.write(
        REPORT / "comparison.json", json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    big.write(REPORT / "report.html", render_html(stats))
    decisions = [dict(r, stage=stage(r, **stats["primary"])) for r in rows]
    for name, items in {
        "decisions": decisions,
        "misses": [
            r for r in decisions if r["stage"] == "pass" and r["truth"] != "SAFE"
        ],
        "age_only_reference": [r for r in decisions if r["truth"] == "ADULT"],
    }.items():
        big.write(WORK / f"{name}.jsonl", "".join(json.dumps(r) + "\n" for r in items))
    for k, data in stats["policies"].items():
        print(k, data["by_stage"], round(data["projected_hours"], 2))


if __name__ == "__main__":
    run()
