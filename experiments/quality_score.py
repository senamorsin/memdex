"""Aggregate one exported pilot file per rater. Missing votes never become zeros."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import beta

DIR = Path("results/planning")


def score(yes, votes):
    if not 0 <= yes <= votes:
        raise ValueError("Invalid counts")
    if votes == 0:
        return None, None, None
    a, b = 2 + yes, 2 + votes - yes
    lower, upper = beta.ppf([0.025, 0.975], a, b)
    return 100 * a / (a + b), float(100 * lower), float(100 * upper)


def aggregate(manifest, files):
    pairs = {p["id"]: p for p in manifest["pairs"]}
    total = Counter()
    positives = Counter()
    for path in files:
        export = json.loads(path.read_text())
        if export["version"] != manifest["version"]:
            raise ValueError(f"{path.name}: pilot version mismatch")
        seen = set()
        for row in export["ratings"]:
            key = row["pair_id"]
            pair = pairs[key]
            if key in seen or {row["left"], row["right"]} != {pair["a"], pair["b"]}:
                raise ValueError("Duplicate or mismatched pair")
            seen.add(key)
            choice = row["choice"]
            if choice == "skip":
                continue
            if choice not in ("a", "b", "both", "neither"):
                raise ValueError("Unknown choice")
            for side, value in (("left", "a"), ("right", "b")):
                ident = row[side]
                total[ident] += 1
                positives[ident] += int(choice in (value, "both"))
    rows = []
    for p in pairs.values():
        for ident in (p["a"], p["b"]):
            yes, n = positives[ident], total[ident]
            mean, low, high = score(yes, n)
            rows.append(
                {
                    "id": ident,
                    "pair_id": p["id"],
                    "language": p["language"],
                    "yes": yes,
                    "votes": n,
                    "quality": mean,
                    "lower95": low,
                    "upper95": high,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=DIR / "quality_votes.parquet")
    args = parser.parse_args()
    if len({p.resolve() for p in args.files}) != len(args.files):
        parser.error("Provide each participant's final file once")
    rows = aggregate(json.loads((DIR / "quality_pairs.json").read_text()), args.files)
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("pair_id", pa.string()),
            ("language", pa.string()),
            ("yes", pa.int64()),
            ("votes", pa.int64()),
            ("quality", pa.float64()),
            ("lower95", pa.float64()),
            ("upper95", pa.float64()),
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=schema), args.out, compression="zstd"
    )
    print("Rated images", sum(r["votes"] > 0 for r in rows), "out of", len(rows))
