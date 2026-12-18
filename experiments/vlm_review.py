"""Blind, image-stratified review of development captions and joke explanations."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments"
CACHE = ROOT / "results/vlm/review"
FILES = ROOT / "results/vlm"
PLAN = OUT / "vlm_review_ids.csv"
FIELDS = ["id", "variant", "caption_grade", "meaning_grade", "notes"]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def selection():
    ids = defaultdict(set)
    rows = pq.read_table(
        ROOT / "data/queries.parquet",
        columns=["target_meme_id", "query_type"],
        filters=[("split", "=", "dev")],
    ).to_pylist()
    for row in rows:
        ids[row["target_meme_id"]].add(row["query_type"])
    chosen = []
    for source, text, n in [("y", True, 8), ("y", False, 1), ("f", True, 4), ("f", False, 2)]:
        pool = [i for i in ids if i.startswith(source) and ("text" in ids[i]) == text]
        pool.sort(key=lambda i: hashlib.sha256(f"memdex-review-2026-12-17:{i}".encode()).digest())
        assert len(pool) >= n
        chosen.extend({"id": i, "has_text": str(int(text))} for i in pool[:n])
    return sorted(chosen, key=lambda x: x["id"])


def prepare(candidates):
    if (CACHE / "key.json").exists():
        raise FileExistsError("Assigned review already exists")
    if len(candidates) < 2:
        raise ValueError("Provide at least two completed variants")
    selected = [x["id"] for x in selection()]
    keyed = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for variant in candidates:
        if not variant.endswith("_balanced_cyr_small"):
            raise ValueError(variant)
        rows = pq.read_table(
            FILES / f"{variant}.parquet",
            columns=["id", "caption", "meaning", "vlm_status"],
            filters=[("id", "in", selected)],
        ).to_pylist()
        assert len(rows) == len(selected)
        keyed[variant] = {r["id"]: r for r in rows}
    answers = []
    key = {}
    for i in selected:
        order = list(keyed)
        random.SystemRandom().shuffle(order)
        key[i] = {}
        for j, name in enumerate(order):
            letter = chr(65 + j)
            key[i][letter] = name
            row = keyed[name][i]
            answers.append(
                {"id": i, "slot": letter, "caption": row["caption"], "meaning": row["meaning"]}
            )
    (CACHE / "key.json").write_text(json.dumps(key, indent=2))
    write_csv(CACHE / "blind.csv", ["id", "slot", "caption", "meaning"], answers)
    write_csv(
        CACHE / "grades.csv",
        ["id", "slot", *FIELDS[2:]],
        [{"id": x["id"], "slot": x["slot"]} for x in answers],
    )


def score():
    grades = read_csv(CACHE / "grades.csv")
    blind = read_csv(CACHE / "blind.csv")
    assert len(grades) == len(blind)
    assert {(g["id"], g["slot"]) for g in grades} == {(r["id"], r["slot"]) for r in blind}
    for g in grades:
        assert g["caption_grade"] in ("0", "1", "2") and g["meaning_grade"] in ("0", "1", "2")
        assert g["notes"].strip()
    key = json.loads((CACHE / "key.json").read_text())
    for g in grades:
        g["variant"] = key[g["id"]][g.pop("slot")]
    write_csv(OUT / "vlm_review.csv", FIELDS, grades)
    summary = []
    for name in sorted({g["variant"] for g in grades}):
        rows = [g for g in grades if g["variant"] == name]
        assert len(rows) == 15
        for field in ("caption_grade", "meaning_grade"):
            values = [int(g[field]) for g in rows]
            summary.append(
                {
                    "variant": name,
                    "field": field,
                    "mean": round(mean(values), 4),
                    "n0": values.count(0),
                    "n1": values.count(1),
                    "n2": values.count(2),
                }
            )
    write_csv(
        OUT / "vlm_review_summary.csv", ["variant", "field", "mean", "n0", "n1", "n2"], summary
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["plan", "prepare", "score"])
    parser.add_argument("variants", nargs="*")
    args = parser.parse_args()
    if args.step == "plan" and not PLAN.exists():
        write_csv(PLAN, ["id", "has_text"], selection())
    assert selection() == read_csv(PLAN)
    if args.step == "prepare":
        prepare(args.variants)
    elif args.step == "score":
        score()
