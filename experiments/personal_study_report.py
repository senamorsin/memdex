"""Read-only local report of blind votes and randomized search sessions."""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean, median

import numpy as np

from experiments.personalization_metrics import bootstrap

DATABASE = Path("data/private/personal-study.sqlite3")
ARMS = ("normal", "personal")


def ratio(total, count):
    return total / count if count else None


def interval(values):
    if values is None:
        return None
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def participant_mean(by_person, seed, samples):
    values = [fmean(group) for group in by_person.values()]
    lo, hi = bootstrap(values, samples, seed)
    return {
        "participants": len(values),
        "mean": fmean(values) if values else None,
        "ci95": [lo, hi] if lo is not None else None,
    }


def votes(rows, field, seed, samples):
    counts = Counter()
    by_person = defaultdict(list)
    for row in rows:
        answer = row[field]
        if answer is None:
            counts["missing"] += 1
            continue
        if answer == "skip":
            counts["skipped"] += 1
            continue
        if answer == "tie":
            counts["ties"] += 1
            score = 0.5
        elif answer == row["side"]:
            counts["wins"] += 1
            score = 1.0
        else:
            counts["losses"] += 1
            score = 0.0
        by_person[row["participant"]].append(score)
    stats = participant_mean(by_person, seed, samples)
    stats["win_rate"] = stats.pop("mean")
    stats["answers"] = sum(len(v) for v in by_person.values())
    for key in ("wins", "ties", "losses", "skipped", "missing"):
        stats[key] = counts[key]
    return stats


def comparison_metrics(rows, seed, samples):
    """Use all comparable pairs, independently of whether a vote was cast."""
    values = [(r["participant"], json.loads(r["metrics"] or "{}")) for r in rows]
    metrics = {}
    for key in ("diversity", "repeat", "coverage", "overlap", "shift"):
        control, delta = defaultdict(list), defaultdict(list)
        for person, pair in values:
            if key in ("overlap", "shift"):
                if pair.get(key) is not None:
                    delta[person].append(pair[key])
                continue
            left = pair.get("control", {}).get(key)
            right = pair.get("variant", {}).get(key)
            if left is not None and right is not None:
                control[person].append(left)
                delta[person].append(right - left)
        stats = participant_mean(delta, seed, samples)
        stats["pairs"] = sum(len(v) for v in delta.values())
        if key not in ("overlap", "shift"):
            stats["delta"] = stats.pop("mean")
            stats["delta_ci95"] = stats.pop("ci95")
            ref = fmean(fmean(v) for v in control.values()) if control else None
            stats["control"] = ref
            stats["variant"] = ref + stats["delta"] if control else None
            stats["relative_delta"] = ratio(stats["delta"], ref)
        metrics[key] = stats
    return metrics


def comparisons(db, seed, samples):
    groups = defaultdict(list)
    for row in db.execute("""
        SELECT participant, kind, settings, side, metrics, fallback,
               choice, relevance, diversity FROM pairs ORDER BY participant, token
    """):
        settings = json.dumps(json.loads(row["settings"]), sort_keys=True)
        groups[row["kind"], settings].append(row)
    for (kind, settings), rows in sorted(groups.items()):
        yield {
            "kind": kind,
            "settings": json.loads(settings),
            "pairs": len(rows),
            "participants": len({r["participant"] for r in rows}),
            "fallback": sum(bool(r["fallback"]) for r in rows),
            "variant_left": sum(r["side"] == "left" for r in rows),
            "votes": {
                key: votes(rows, key, seed, samples)
                for key in ("choice", "relevance", "diversity")
            },
            "metrics": comparison_metrics(rows, seed, samples),
        }


# A position is absolute in the ordered result, even on a subsequent page.
# Collapse saves before aggregation so multiple clicks never inflate latency counts.
EXPOSURES = """
    SELECT e.participant, e.session, e.variant, e.shown, e.offset,
           json_array_length(e.items) AS n, e.elapsed, e.fallback,
           e.cached, e.error, e.reformulation,
           (SELECT MIN(s.saved) FROM saves s
            WHERE s.participant = e.participant AND s.exposure = e.exposure
              AND s.position BETWEEN e.offset + 1 AND MIN(10, e.offset + json_array_length(e.items))
              AND s.saved >= e.shown AND e.error = 0) AS first_save
    FROM exposures e ORDER BY e.participant, e.session, e.shown
"""


def resample(sessions, samples, rng):
    """Sample participants with replacement, keeping every one of their sessions."""
    if len(sessions) < 2 or not samples:
        return None
    counts = np.asarray(list(sessions.values()))
    results = np.empty(samples)
    block = max(1, min(128, 1_000_000 // len(counts)))
    for start in range(0, samples, block):
        size = min(block, samples - start)
        ids = rng.integers(len(counts), size=(size, len(counts)))
        total, wins = counts[ids].sum(axis=1).T
        results[start : start + size] = wins / total
    return results


def search_group(rows, samples, rng):
    sessions = {}
    times = []
    counts = Counter()
    for r in rows:
        key = (r["participant"], r["session"])
        session = sessions.setdefault(
            key, {"start": r["shown"], "saved": None, "reform": False}
        )
        session["reform"] |= bool(r["reformulation"])
        saved = r["first_save"]
        if saved is not None and (session["saved"] is None or saved < session["saved"]):
            session["saved"] = saved
        for flag in ("error", "fallback", "cached"):
            counts[flag] += bool(r[flag])
        counts["empty"] += not r["error"] and r["n"] == 0
        if not (r["offset"] or r["cached"] or r["error"]):
            elapsed = r["elapsed"]
            if elapsed is not None and math.isfinite(elapsed) and elapsed >= 0:
                times.append(elapsed)

    people = defaultdict(lambda: [0, 0])
    delays = []
    for (person, _), s in sessions.items():
        people[person][0] += 1
        if s["saved"] is not None:
            people[person][1] += 1
            delays.append(s["saved"] - s["start"])
    estimates = resample(people, samples, rng)
    stats = {
        "participants": len(people),
        "sessions": len(sessions),
        "successful_sessions": len(delays),
        "save10": ratio(len(delays), len(sessions)),
        "save10_ci95": interval(estimates),
        "first_save_mean_s": fmean(delays) if delays else None,
        "first_save_median_s": median(delays) if delays else None,
        "reformulation_rate": ratio(
            sum(s["reform"] for s in sessions.values()), len(sessions)
        ),
        "exposures": len(rows),
        "errors": counts["error"],
        "error_rate": ratio(counts["error"], len(rows)),
        "empty": counts["empty"],
        "empty_rate": ratio(counts["empty"], len(rows) - counts["error"]),
        "fallback": counts["fallback"],
        "fallback_rate": ratio(counts["fallback"], len(rows)),
        "cached": counts["cached"],
        "render_samples": len(times),
        "p95_ms": float(np.quantile(times, 0.95)) if times else None,
    }
    return stats, estimates


def ab(rows, seed, samples):
    groups = {arm: [] for arm in ARMS}
    participants = defaultdict(set)
    for r in rows:
        participants[r["participant"]].add(r["variant"])
    for r in rows:
        if len(participants[r["participant"]]) == 1:
            groups[r["variant"]].append(r)
    result = {"excluded_crossovers": sum(len(v) > 1 for v in participants.values())}
    rng = np.random.default_rng(seed)
    result["normal"], normal = search_group(groups["normal"], samples, rng)
    result["personal"], personal = search_group(groups["personal"], samples, rng)
    for key in ("save10", "p95_ms"):
        left, right = (result[arm][key] for arm in ARMS)
        delta = right - left if None not in (left, right) else None
        result[f"{key}_delta"] = delta
    base = result["normal"]["save10"]
    diff = result["save10_delta"]
    result["save10_relative_delta"] = ratio(diff, base) if diff is not None else None
    paired = normal is not None and personal is not None
    result["save10_delta_ci95"] = interval(personal - normal) if paired else None
    result["save10_relative_delta_ci95"] = (
        interval((personal - normal) / normal)
        if paired and np.all(normal > 0)
        else None
    )
    return result


def report(path=DATABASE, *, seed=42, samples=1000):
    path = Path(path)
    result = {
        "seed": seed,
        "bootstrap": samples,
        "status": "missing",
        "comparisons": [],
        "ab": ab([], seed, samples),
    }
    if not path.exists():
        return result
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        tables = {
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        result["status"] = "ok" if tables else "empty"
        if "pairs" in tables:
            result["comparisons"] = list(comparisons(db, seed, samples))
        if {"exposures", "saves"} <= tables:
            result["ab"] = ab(db.execute(EXPOSURES).fetchall(), seed, samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DATABASE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.seed < 0 or args.bootstrap < 0:
        parser.error("Seed and number of bootstrap samples must be nonnegative")
    print(
        json.dumps(
            report(args.db, seed=args.seed, samples=args.bootstrap),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
