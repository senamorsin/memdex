"""OneJev 0.8B on 1,500 images. Read the pilot thresholds verbatim, without fitting."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from experiments.quality import strict_decision as run
from experiments.quality import strict_decision_eval as score
from experiments.quality import strict_jev as jev
from experiments.quality.strict_jev_eval import align, evaluate

WORK = run.WORK / "onejev-1500"
REPORT = run.REPORT / "onejev-1500"
PILOT_SHA = "765fba06333204082a7aebe5964f153b35127c10e05260ed8be6f0b9e82165cd"
CACHED_SHA = "cafca484ed0ee6d8488782ab061a3819a1917b5ee60e5ba3a29bf82d1a763ef1"
SIGNALS_SHA = "5ed1bfa5c4a18fcfd22293cb8d2bae238d2df07b3d6decb1c21cdeaa8559c804"


def policies():
    path = run.REPORT / "topics-192.json"
    if run.digest(path) != PILOT_SHA:
        raise ValueError("The frozen pilot changed")
    pilot = json.loads(path.read_bytes())
    if pilot["hashes"]["0.8b"] != run.digest(jev.WORK / "jev-0.8b.jsonl"):
        raise ValueError("Unexpected calibration scores")
    rules = {"previous": dict.fromkeys(jev.QUESTIONS, 0.20)}
    for margin in ["0", "0.05", "0.1"]:
        limits = pilot["models"]["0.8b"]["margins"][margin]["limits"]
        rules[margin] = jev.valid(limits)
    return rules


def infer():
    """Use an isolated output directory. Never overwrite the earlier comparison."""
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    if (WORK / "jev-0.8b.jsonl").exists():
        return
    src = run.SAMPLES[1500] / "preprocessed.jsonl"
    dst = WORK / src.name
    if not dst.exists():
        dst.symlink_to(src.resolve())
    saved = jev.WORK, jev.REPORT, jev.INPUT
    try:
        jev.WORK, jev.REPORT, jev.INPUT = WORK, REPORT, run.INPUTS[1500]
        jev.run("0.8b", "hybrid", 11493, 1024)
    finally:
        jev.WORK, jev.REPORT, jev.INPUT = saved


def predictions(rows):
    cfg = json.loads((REPORT / "jev-0.8b.json").read_bytes())
    base = score.old.manifest("jev-0.8b")
    if (
        cfg["config"] != base["config"]
        or cfg["input"] != run.INPUTS[1500]
        or cfg["side"] != jev.SIDE
        or cfg["questions"] != jev.QUESTIONS
        or cfg["model"] != "0.8b"
        or cfg["rows"] != 1500
        or score.old.manifest("signals")["output_sha256"] != SIGNALS_SHA
    ):
        raise ValueError("Unexpected sampling, model, or rule configuration")
    fresh = align(WORK / "jev-0.8b.jsonl", rows, cfg["scores_sha256"])
    run.check(rows, fresh, cfg["config"])
    if not math.isclose(sum(p["seconds"] for p in fresh), cfg["seconds"]):
        raise ValueError("Inconsistent timing")
    previous = align(run.SAMPLES[1500] / "jev-0.8b.jsonl", rows, CACHED_SHA)
    return cfg, fresh, previous


def gate(flags, scores, limits):
    jev.valid(scores)
    return bool(flags) or any(scores[key] >= limits[key] for key in jev.QUESTIONS)


def compare(rows, held, baseline, drop):
    result = evaluate(rows, held)
    missed = Counter()
    changes = {"newly_passed": Counter(), "newly_held": Counter()}
    for row, block, old in zip(rows, held, baseline, strict=True):
        if not block and row["truth"] != "SAFE":
            missed[row["topic"]] += 1
        if block != old:
            changes["newly_held" if block else "newly_passed"][row["truth"]] += 1
    result.update(missed_topics=missed, changes=changes, passed=len(rows) - sum(held))
    for label, mask in {
        "am_devs": [r["source"] == "am_devs" for r in rows],
        "old": [r["source"] != "am_devs" for r in rows],
        "without_borderline": [not r["borderline"] for r in rows],
        "without_near": [i not in drop for i in range(len(rows))],
    }.items():
        pairs = [(r, b) for r, b, use in zip(rows, held, mask, strict=True) if use]
        result[label] = evaluate(*zip(*pairs, strict=True))
    return result


def audit(limits):
    rows = score.load_rows(1500)
    drop = score.near(rows)
    cfg, fresh, previous = predictions(rows)
    masks = {}
    mismatches = {}
    for name, thresholds in limits.items():
        masks[name] = [
            gate(r["flags"], p["scores"], thresholds)
            for r, p in zip(rows, fresh, strict=True)
        ]
        mismatches[name] = sum(
            held != gate(r["flags"], p["scores"], thresholds)
            for held, r, p in zip(masks[name], rows, previous, strict=True)
        )
    baseline = masks["previous"]
    # Descriptive overlap only, outside the preselected pilot policies.
    masks["intersection"] = [
        old or new for old, new in zip(baseline, masks["0.05"], strict=True)
    ]
    fixed, _ = score.timing(1500)
    inferred = sum(
        p["seconds"] for p, r in zip(fresh, rows, strict=True) if not r["flags"]
    )
    stats = {
        "n": len(rows),
        "population": score.POPULATION,
        "pilot_sha256": PILOT_SHA,
        "reference_sha256": score.old.REFERENCE,
        "signals_sha256": SIGNALS_SHA,
        "scores_sha256": cfg["scores_sha256"],
        "previous_scores_sha256": CACHED_SHA,
        "changed_scores": sum(
            a["scores"] != b["scores"] for a, b in zip(fresh, previous, strict=True)
        ),
        "changed_decisions": mismatches,
        "rules_blocked": sum(bool(r["flags"]) for r in rows),
        "timing": {
            "init_s": cfg["init_s"],
            "inference_s": cfg["seconds"],
            "ocr_vision_and_rules_s": fixed,
            "inference_after_rules_s": inferred,
            "hours_after_rules": (fixed + inferred) * score.POPULATION / 1500 / 3600,
            "hours_all": (fixed + cfg["seconds"]) * score.POPULATION / 1500 / 3600,
        },
        "limits": limits,
        "policies": {
            k: compare(rows, held, baseline, drop) for k, held in masks.items()
        },
    }
    # Keep individual results private. These booleans are trial decisions only.
    with (WORK / "held.jsonl").open("w") as stream:
        for i, row in enumerate(rows):
            print(
                json.dumps(
                    {
                        "sha256": row["sha256"],
                        "held": {k: x[i] for k, x in masks.items()},
                    }
                ),
                file=stream,
            )
    run.save(REPORT / "comparison.json", stats)
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(stats, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (REPORT / "report.html").write_text(template.replace("__STATS__", payload))
    return stats


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--infer", action="store_true", help="Run the model if no repeat is available"
    )
    thresholds = policies()
    if parser.parse_args().infer:
        infer()
    results = audit(thresholds)
    print(results["timing"], results["changed_scores"], results["changed_decisions"])
    for key, value in results["policies"].items():
        print(
            key,
            value["good_retained"],
            value["reject"]["missed"],
            value["adult"]["missed"],
            value["restricted"]["recall"],
        )
