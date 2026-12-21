"""Model agreement on a fixed sample. A probe cannot establish true safety recall."""

import argparse
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality.catalogue import PRIORITY
from experiments.quality.context import BASE, OUT, ROOT, put, read
from experiments.quality.encode import load
from experiments.quality.reference import shuffle
from src.content_filter import CATEGORIES, CORE

GROUP = ROOT / "vision_audit"
SAMPLE = GROUP / "strata.json"


def prepare():
    GROUP.mkdir(parents=True, exist_ok=True)
    reference = load(BASE / "facets.parquet")
    blocked = set(read(PRIORITY))
    data = pq.read_table(
        BASE / "indexed.parquet",
        columns=["id", "image_path", "sha256", "ocr_raw", "ocr_status"],
    ).to_pylist()
    source = {r["id"]: r for r in data if r["id"] not in blocked}
    selected = {}

    def take(name, seq, n):
        keep = shuffle((k for k in seq if k not in selected), "vision-check-" + name)[
            :n
        ]
        if len(keep) != n:
            raise ValueError("Not enough examples for " + name)
        selected.update(dict.fromkeys(keep, name))

    take("visible", [k for k in source if reference[k]["visible"]], 300)
    take(
        "no_text",
        [
            k
            for k, v in source.items()
            if v["ocr_status"] == "no_text" and reference[k]["visible"]
        ],
        100,
    )
    take(
        "vision_hold",
        [k for k in source if "visual" in (reference[k]["review"] or [])],
        100,
    )
    take(
        "text_hold",
        [k for k in source if "text" in (reference[k]["review"] or [])],
        100,
    )
    put(SAMPLE, selected, lock=True)
    order = shuffle(selected, "vision-check-mix")
    t = pa.Table.from_pylist([source[k] for k in order])
    pq.write_table(t.select(["id", "image_path", "sha256"]), GROUP / "images.parquet")
    pq.write_table(t.select(["id", "ocr_status", "ocr_raw"]), GROUP / "ocr.parquet")
    print(Counter(selected.values()))


def agreement(rows, a, b, which, threshold):
    counts = Counter()
    for k in rows:
        if not a[k]["ok"] or not b[k]["ok"]:
            counts["failed"] += 1
            continue
        if a[k]["sha256"] != b[k]["sha256"]:
            raise ValueError("misaligned visuals")
        x = any(a[k][c] >= threshold for c in which)
        y = any(b[k][c] >= threshold for c in which)
        counts[
            ["neither", "first_only", "second_only", "both"][int(x) + 2 * int(y)]
        ] += 1
    n = len(rows) - counts["failed"]
    union = n - counts["neither"]
    return {
        "n": n,
        "failed": counts["failed"],
        "neither": counts["neither"],
        "both": counts["both"],
        "first_only": counts["first_only"],
        "second_only": counts["second_only"],
        "agreement": (n - counts["first_only"] - counts["second_only"]) / n
        if n
        else None,
        "jaccard": counts["both"] / union if union else None,
    }


def compare():
    sets = read(SAMPLE)
    primary = load(ROOT / "catalogue/review.parquet")
    results = {}
    for path in GROUP.glob("review-*.parquet"):
        auxiliary = load(path)
        key = path.stem.removeprefix("review-")
        if set(sets) != set(auxiliary):
            raise ValueError("partial audit")
        result = {}
        for name in sorted(set(sets.values())):
            rows = [k for k, v in sets.items() if v == name]
            metrics = {}
            for category in ("core", "any", *CATEGORIES):
                which = (
                    CORE
                    if category == "core"
                    else CATEGORIES
                    if category == "any"
                    else [category]
                )
                metrics[category] = {
                    status: agreement(rows, primary, auxiliary, which, value)
                    for value, status in ((1, "any_signal"), (2, "strong"))
                }
            result[name] = metrics
            print(name, key, metrics["core"]["any_signal"])
        results[key] = result
    if not results:
        raise ValueError("run the second model")
    put(OUT / "vision_agreement.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "compare"])
    if p.parse_args().action == "prepare":
        prepare()
    else:
        compare()
