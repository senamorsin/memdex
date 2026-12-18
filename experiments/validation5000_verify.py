"""Verify the assembled dataset without printing private search texts."""

import argparse
import collections
import json
import sqlite3
import statistics
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq


def fail(message):
    raise ValueError(message)


def normalized(text):
    return " ".join(
        unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split()
    )


def by_unique(rows, field):
    output = {r[field]: r for r in rows}
    if len(output) != len(rows):
        fail(f"Duplicate {field}")
    return output


def style(texts):
    words = [len(t.split()) for t in texts]
    return {
        "count": len(words),
        "median_words": statistics.median(words) if words else None,
        "at_most_three_words": sum(x <= 3 for x in words),
        "at_most_three_fraction": sum(x <= 3 for x in words) / len(words)
        if words
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/validation5000/final")
    )
    args = parser.parse_args()
    tables = {
        name: pq.read_table(args.dataset / f"{name}.parquet").to_pylist()
        for name in ("memes", "queries", "expected", "qrels")
    }
    memes, queries, expected, qrels = (
        tables[x] for x in ("memes", "queries", "expected", "qrels")
    )
    if any(len(x) != 5000 for x in (memes, queries, expected)):
        fail("Expected 5,000 memes, queries, and expected rows")
    by_id = by_unique(memes, "id")
    q_by_id = by_unique(queries, "query_id")
    by_unique(queries, "target_meme_id")
    exp_by_id = by_unique(expected, "query_id")
    if set(q_by_id) != set(exp_by_id) or set(by_id) != {
        q["target_meme_id"] for q in queries
    }:
        fail("Memes, queries, and expected are not one-to-one")
    if collections.Counter(m["split"] for m in memes) != {"dev": 3000, "test": 2000}:
        fail("Incorrect split distribution")
    seen = set()
    sha = set()
    for meme in memes:
        if meme["sha256"] in sha or not Path(meme["image_path"]).is_file():
            fail("Duplicate SHA256 or missing image")
        sha.add(meme["sha256"])
    for q in queries:
        query = normalized(q["query_text"])
        if not query or query in seen:
            fail("Empty or duplicated normalized query")
        seen.add(query)
        item = exp_by_id[q["query_id"]]
        if (
            item["meme_id"] != q["target_meme_id"]
            or q["split"] != by_id[q["target_meme_id"]]["split"]
        ):
            fail("Query target, expected target, or split mismatch")
        if item["visually_reviewed"] != q["visually_reviewed"]:
            fail("Expected review status differs from query")
    approved = {
        (q["query_id"], q["target_meme_id"]) for q in queries if q["visually_reviewed"]
    }
    observed = {(r["query_id"], r["meme_id"]) for r in qrels if r["relevance"] == 2}
    if len(qrels) != len(observed) or observed != approved:
        fail("Qrels must contain exactly the reviewed positives with relevance 2")
    dev = [int(x["phash"], 16) for x in memes if x["split"] == "dev"]
    test = [int(x["phash"], 16) for x in memes if x["split"] == "test"]
    if any((a ^ b).bit_count() <= 6 for a in dev for b in test):
        fail("Close pHash images cross splits")
    old = pq.read_table("data/memes.parquet", columns=["sha256", "phash"]).to_pylist()
    if sha & {r["sha256"] for r in old}:
        fail("SHA256 overlap with old validation")
    old_hashes = [int(r["phash"], 16) for r in old]
    if any((a ^ b).bit_count() <= 6 for a in dev + test for b in old_hashes):
        fail("pHash overlap with old validation")
    exclusions = set(
        pq.read_table("data/full/training_exclusions.parquet", columns=["id"])
        .column("id")
        .to_pylist()
    )
    if set(by_id) & exclusions:
        fail("Known overlap with old validation")
    previous = set(json.loads(Path("results/hit100_5000/ids.json").read_text()))
    result = {
        "status": "ok",
        "images": len(memes),
        "reviewed_positives": len(qrels),
        "previous_index_5000_overlap": len(previous & set(by_id)),
        "generated_style": style([q["query_text"] for q in queries]),
    }
    log = Path("data/private/searches.sqlite3")
    if log.exists():
        with sqlite3.connect(log.resolve().as_uri() + "?mode=ro", uri=True) as db:
            rows = db.execute(
                "SELECT query_text FROM searches WHERE origin='typed' AND status='ok'"
            )
            user_queries = {q[0].strip() for q in rows if q[0].strip()}
        result["user_style_unique"] = style(user_queries)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
