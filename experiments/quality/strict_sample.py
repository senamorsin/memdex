"""Reproducible, source-stratified throughput sample. Never reopen old exclusions."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

WORK = Path("data/private/strict_pilot")
REPORT = Path("results/strict_pilot")


def collect(folder):
    reasons = json.loads(Path("data/final/audit.json").read_text())["reasons"]
    with closing(
        sqlite3.connect("file:data/private/accounts.sqlite3?mode=ro", uri=True)
    ) as db:
        hidden = {
            k
            for (k,) in db.execute(
                "SELECT meme FROM catalogue_hidden WHERE scope='full'"
            )
        }
    known = set()
    groups = defaultdict(list)
    columns = ["id", "sha256", "image_path"]
    for source, file in [
        ("base", "data/full/indexed.parquet"),
        (None, "data/final/current/extra.parquet"),
    ]:
        for row in pq.read_table(
            file, columns=columns if source else columns + ["source"]
        ).to_pylist():
            sha = row["sha256"]
            known.add(sha)
            if reasons.get(sha) == "selected" and row["id"] not in hidden:
                row["source"] = source or row["source"]
                groups[row["source"]].append(row)
    if sum(map(len, groups.values())) + len(hidden) != list(reasons.values()).count(
        "selected"
    ):
        raise ValueError("Check catalogue, aliases and manual exclusions")
    known.update(
        pq.read_table("data/final/input/records.parquet", columns=["sha256"])[
            "sha256"
        ].to_pylist()
    )
    seen = set()
    for path in sorted(folder.rglob("*.jpg")):
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha not in known and sha not in seen:
            groups["am_devs"].append(
                {
                    "id": "ext-" + sha,
                    "sha256": sha,
                    "source": "am_devs",
                    "image_path": str(path),
                }
            )
        seen.add(sha)
    return groups


def sample(groups, n, seed):
    rng = random.Random(seed)
    size = sum(map(len, groups.values()))
    if not len(groups) <= n <= size:
        raise ValueError("Invalid sample size")
    quota = {k: len(v) * n / size for k, v in groups.items()}
    counts = {k: max(1, int(q)) for k, q in quota.items()}
    while sum(counts.values()) != n:
        step = 1 if sum(counts.values()) < n else -1
        eligible = [k for k in groups if 1 <= counts[k] + step <= len(groups[k])]
        counts[max(eligible, key=lambda k: step * (quota[k] - counts[k]))] += step
    items = [r for k in groups for r in rng.sample(groups[k], counts[k])]
    rng.shuffle(items)
    return items, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--seed", type=int, default=231226)
    args = parser.parse_args()
    os.umask(0o077)
    for folder in (WORK, REPORT):
        folder.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    groups = collect(Path.home() / "Downloads/am_devs")
    rows, counts = sample(groups, args.size, args.seed)
    (WORK / "sample.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = {
        "population": {k: len(v) for k, v in groups.items()},
        "sample": counts,
        "seed": args.seed,
        "seconds": perf_counter() - t,
    }
    (REPORT / "sample.json").write_text(json.dumps(stats, indent=2))
    print(stats)
