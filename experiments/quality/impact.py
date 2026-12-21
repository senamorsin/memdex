"""Measure the effect of extra filtering on the unchanged, saved Edge search ranking."""

import argparse
import csv
import json

import numpy as np

from experiments.quality.context import BASE, OUT, put, read
from experiments.quality.encode import load
from experiments.validation5000_metrics import DATA, RUN, load_rows, values
from src.clearance import overlay, screened
from src.fusion import refine


def position(order, target, allowed):
    result = [k for k in order if k in allowed]
    return result.index(target) + 1 if target in result else 101


def stats(pos):
    if not pos:
        return {"n": 0}
    val = values(pos)
    return {
        "n": len(pos),
        **{
            k: val[k]
            for k in (
                "hit@1",
                "hit@4",
                "hit@12",
                "hit@4_count",
                "hit@12_count",
                "mrr@10",
            )
        },
    }


def run(initial_only=False):
    old = {k for k, row in load(BASE / "facets.parquet").items() if row["visible"]}
    new = (
        old
        if initial_only
        else set(screened(overlay("full"), BASE / "indexed.parquet"))
    )
    if new - old:
        raise ValueError("reopened records")
    queries = load_rows(DATA / "queries.parquet", "query_id")
    initial = load_rows(RUN / "before.parquet", "query_id")
    reranked = load_rows(RUN / "ranks.parquet", "query_id")
    spec = read(RUN / "selected.json")["edge"]
    output = {
        "before": [],
        "after": [],
        "before_on_common": [],
        "after_on_common": [],
        "before_on_reviewed_common": [],
        "after_on_reviewed_common": [],
    }
    for key, q in queries.items():
        if q["split"] != "test":
            continue
        row = reranked[key]
        target = q["target_meme_id"]
        assert row["before"] == initial[key]["before"]
        order = refine(
            np.array(initial[key]["scores"], np.float32),
            np.array(row["logits"], np.float32),
            20,
            spec["alpha"],
            spec["keep_first"],
        )
        full = [row["before"][i] for i in order] + row["before"][20:]
        a, b = position(full, target, old), position(full, target, new)
        output["before"].append(a)
        output["after"].append(b)
        if target in new:
            if b > a:
                raise ValueError("Unexpected ranking change on common queries")
            output["before_on_common"].append(a)
            output["after_on_common"].append(b)
            if q["visually_reviewed"]:
                output["before_on_reviewed_common"].append(a)
                output["after_on_reviewed_common"].append(b)
    result = {name: stats(pos) for name, pos in output.items()}
    with (RUN / "moderated.csv").open() as f:
        previous = next(
            row
            for row in csv.DictReader(f)
            if row["stage"] == "selected"
            and row["model"] == "edge"
            and row["group"] == "test"
        )
    for key in ("n", "hit@1", "hit@4", "hit@12", "mrr@10"):
        if not np.isclose(result["before"][key], float(previous[key])):
            raise ValueError("baseline mismatch")
    result["before_eligible_count"] = sum(
        r["split"] == "test" and r["target_meme_id"] in old for r in queries.values()
    )
    result["newly_held_targets"] = (
        result["before_eligible_count"] - result["after_on_common"]["n"]
    )
    print(json.dumps(result, indent=2))
    if not initial_only:
        put(OUT / "search_impact.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial-only", action="store_true")
    run(p.parse_args().initial_only)
