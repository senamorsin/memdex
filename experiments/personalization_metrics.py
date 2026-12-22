"""Metrics for paired offline replay. Never treat missing judgements as negatives."""

import math
from collections import defaultdict
from itertools import groupby

import numpy as np


def relevance(ids, judgments):
    """Only score fully judged top tens, using the same ideal for all arms."""
    top = ids[:10]
    covered = sum(key in judgments for key in top)
    ideal = sorted(judgments.values(), reverse=True)[:10]
    complete = bool(judgments) and covered == len(top)
    no_ideal = complete and not any(ideal)
    positives = {k for k, grade in judgments.items() if grade == 2}
    result = {
        "judged_fraction": covered / len(top) if top else None,
        "graded": int(complete),
        "zero_ideal": int(no_ideal),
        "known_hit10": int(bool(positives.intersection(top))) if positives else None,
        "ndcg10": None,
        "hit1": None,
        "hit10": None,
        "mrr10": None,
    }
    if complete:
        grades = [judgments[key] for key in top]
        first = next((i for i, g in enumerate(grades, 1) if g == 2), None)
        result.update(
            hit1=int(first == 1),
            hit10=int(first is not None),
            mrr10=1 / first if first else 0,
        )
        if not no_ideal:

            def dcg(values):
                return sum(
                    (2**g - 1) / math.log2(pos + 2) for pos, g in enumerate(values)
                )

            result["ndcg10"] = dcg(grades) / dcg(ideal)
    return result


def temporal_split(model, newest_first):
    """Deduplicate active representatives before withholding the latest 20%."""
    visible = model._visible(newest_first)
    if len(visible) < 10:
        return None
    n = math.ceil(len(visible) / 5)
    return visible[n:], set(visible[:n])


def bootstrap(deltas, samples, seed):
    """Resample whole paired query or profile means, never individual cards."""
    if len(deltas) < 2 or not samples:
        return None, None
    rng = np.random.default_rng(seed)
    values = np.asarray(deltas, dtype=np.float64)
    means = []
    for start in range(0, samples, 128):
        indices = rng.integers(
            len(values), size=(min(samples - start, 128), len(values))
        )
        means.extend(values[indices].mean(axis=1))
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def aggregate(rows, *, seed, samples):
    """Pool within a query first. Input must be grouped by query or feed profile."""
    groups = defaultdict(lambda: [0, 0, 0.0, 0.0])
    effects = defaultdict(list)
    completed = set()
    for unit, batch in groupby(rows, key=lambda row: row["query"] or row["profile"]):
        if unit in completed:
            raise ValueError("A query or feed profile occurred in multiple blocks")
        completed.add(unit)
        sums = defaultdict(lambda: [0, 0.0, 0.0])
        for row in batch:
            dimensions = [
                ("all", "all"),
                ("size", str(row["size"])),
                ("profile", row["kind"]),
            ]
            if row["query"]:
                dimensions.append(("type", row["type"]))
            for metric, value in row["metrics"].items():
                baseline = row["control"][metric]
                if baseline is None or value is None:
                    continue
                for field, category in dimensions:
                    key = (row["variant"], row["reference"], metric, field, category)
                    totals = sums[key]
                    totals[0] += 1
                    totals[1] += baseline
                    totals[2] += value
        for key, (n, left, right) in sums.items():
            totals = groups[key]
            totals[0] += 1
            totals[1] += n
            totals[2] += left / n
            totals[3] += right / n
            if key[3] == "all":
                effects[key].append((right - left) / n)
    output = []
    for key, (units, pairs, left, right) in sorted(groups.items()):
        variant, reference, metric, field, category = key
        baseline, score = left / units, right / units
        delta = score - baseline
        lo, hi = bootstrap(effects.get(key, ()), samples, seed)
        output.append(
            {
                "variant": variant,
                "reference": reference,
                "metric": metric,
                "group": field,
                "value": category,
                "units": units,
                "pairs": pairs,
                "control": baseline,
                "score": score,
                "delta": delta,
                "relative_delta": delta / baseline if baseline else None,
                "delta_lo95": lo,
                "delta_hi95": hi,
            }
        )
    return output
