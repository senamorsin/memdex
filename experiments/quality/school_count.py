"""Count proposed exclusions with the school trial rules. Never publish decisions."""

import hashlib
import json
import math
import os
import re
from time import perf_counter

from experiments.quality import school_rubric as school
from experiments.quality.context import digest, put, read
from src import watermark_filter

OUT = school.OUT / "catalogue"


def route(pool):
    """Use trial priority without the sample cap, split exclusions or language gate."""
    routes = {}
    for key, (_, text) in pool.items():
        for name, pattern in school.STRATA.items():
            if re.search(pattern, text):
                routes[key] = name
                break
    return routes


def counts(pool, routes, scores):
    if routes.keys() != scores.keys() or not routes.keys() <= pool.keys():
        raise ValueError("Incomplete dry run")
    if not all(math.isfinite(x) for x in scores.values()):
        raise ValueError("Invalid classification")
    summary = {}
    for lang in ["all", *sorted({lang for lang, _ in pool.values()})]:
        keys = {
            k for k, (language, _) in pool.items() if lang == "all" or lang == language
        }
        by_topic = {}
        for topic in school.STRATA:
            selected = [k for k in keys if routes.get(k) == topic]
            by_topic[topic] = {
                "checked": len(selected),
                "yes": sum(scores[k] > 0 for k in selected),
            }
        proposed = sum(
            group["yes"] for name, group in by_topic.items() if name != "school"
        )
        summary[lang] = {
            "visible": len(keys),
            "topics": by_topic,
            "proposed": proposed,
            "remaining": len(keys) - proposed,
            "including_control": proposed + by_topic["school"]["yes"],
        }
    return summary


def run():
    os.umask(0o077)
    pool = school.visible_texts()
    routes = route(pool)
    config = [
        digest(school.__file__),
        digest(school.humor_vlm.__file__),
        digest(watermark_filter.PATH),
        sorted((k, pool[k]) for k in routes),
        sorted(routes.items()),
    ]
    stamp = hashlib.sha256(json.dumps(config).encode()).hexdigest()
    path = OUT / f"scores_{stamp}.json"
    scores = read(path) if path.exists() else {}
    if not scores.keys() <= routes.keys():
        raise ValueError("Unknown decisions")
    # Keep the school-only controls separate from the three deletion categories.
    for control in (False, True):
        pending = {
            k: t
            for k, t in routes.items()
            if (t == "school") == control and k not in scores
        }
        if not pending:
            continue
        start = perf_counter()
        print("controls" if control else "candidates", len(pending), flush=True)
        for i, (k, score) in enumerate(school.target_scores(pending), 1):
            scores[k] = score
            if i % 20 == 0 or i == len(pending):
                put(path, scores)
                print(i, len(pending), round(perf_counter() - start, 1), flush=True)
    stats = counts(pool, routes, scores)
    put(OUT / "summary.json", {"stamp": stamp, "counts": stats})
    print(stats)


if __name__ == "__main__":
    run()
