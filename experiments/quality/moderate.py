"""Write an experimental, stricter overlay. The original catalogue is never replaced."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality.catalogue import COLUMNS, POOL
from experiments.quality.context import BASE, OUT, ROOT, digest, put, read
from experiments.quality.encode import load
from experiments.quality.judge import FIELDS, MODEL, config
from src import moderation
from src.content_filter import CATEGORIES, CORE, VERSION, classify_content


def demo():
    folder = ROOT / "demo"
    folder.mkdir(exist_ok=True, parents=True)
    t = pq.read_table("data/memes.parquet", columns=COLUMNS)
    rows = t.to_pylist()
    if not all(digest(r["image_path"]) == r["sha256"] for r in rows):
        raise ValueError("demonstration image changed")
    pq.write_table(t.select(["id", "image_path", "sha256"]), folder / "images.parquet")
    pq.write_table(
        t.select(["id", "ocr_raw", "ocr_status", "ocr_confidence"]),
        folder / "ocr.parquet",
    )
    old = moderation.WORK
    try:
        moderation.WORK = folder
        scores = moderation.screen(rows)
    finally:
        moderation.WORK = old
    baseline = [moderation.classify(r, scores[r["sha256"]]) for r in rows]
    pq.write_table(pa.Table.from_pylist(baseline), folder / "prior.parquet")
    print("demo", len(rows))


def table_schema():
    flags = pa.struct({"state": pa.string(), "evidence": pa.list_(pa.string())})
    return pa.schema(
        {
            "id": pa.string(),
            "sha256": pa.string(),
            "version": pa.string(),
            "adult": pa.bool_(),
            "adult_evidence": pa.list_(pa.string()),
            "review": pa.list_(pa.string()),
            "visible": pa.bool_(),
            "categories": pa.struct({k: flags for k in CATEGORIES}),
        }
    )


def bucket(row):
    return "adult" if row["adult"] else "review" if row["review"] else "visible"


def new_queue(records, old):
    """Partition newly withheld review cases without interpreting flags as verified labels."""
    partitions = Counter()
    for row in records:
        if not row["review"] or bucket(old[row["id"]]) != "visible":
            continue
        symptoms = set(row["review"])
        evidence = {
            source for v in row["categories"].values() for source in v["evidence"]
        }
        if not symptoms <= set(CATEGORIES):
            key = "data_or_screening_hold"
        elif evidence == {"image_uncertain"}:
            key = "only_uncertain_judge"
        elif evidence and evidence <= {"image_uncertain", "image_clear"}:
            key = "only_judge"
        elif not symptoms.intersection(CORE):
            key = "other_categories"
        else:
            key = "core_or_multiple_signals"
        partitions[key] += 1
    return dict(partitions)


def summarize(rows, old, corpus):
    counts = Counter(bucket(r) for r in rows)
    transitions = Counter(bucket(old[r["id"]]) + "_to_" + bucket(r) for r in rows)
    states = {}
    sources = {}
    for k in CATEGORIES:
        states[k] = dict(Counter(r["categories"][k]["state"] for r in rows))
        sources[k] = dict(
            Counter(m for r in rows for m in r["categories"][k]["evidence"])
        )
    decisions = Counter(m for r in rows for m in r["review"] or [])
    confirmed = Counter(m for r in rows for m in r["adult_evidence"] or [])
    group = {}
    for split in ("ru", "en", "no_text", "other"):
        selected = [
            r
            for r in rows
            if (
                corpus[r["id"]]["ocr_status"] == "no_text"
                if split == "no_text"
                else corpus[r["id"]]["language"] == split
                if split != "other"
                else corpus[r["id"]]["language"] not in {"ru", "en"}
            )
        ]
        group[split] = dict(Counter(bucket(r) for r in selected))
    return {
        "version": VERSION,
        "total": len(rows),
        **{k: counts[k] for k in ("visible", "review", "adult")},
        "previous": dict(Counter(bucket(old[r["id"]]) for r in rows)),
        "transitions": dict(transitions),
        "new_queue": new_queue(rows, old),
        "categories": states,
        "core": list(CORE),
        "adult_reasons": dict(confirmed),
        "review_reasons": dict(decisions),
        "signals": sources,
        "groups": group,
    }


def decisions(scope="catalogue", preview=False):
    if scope not in ("catalogue", "demo"):
        raise ValueError("unknown scope")
    source = (
        BASE / "indexed.parquet" if scope == "catalogue" else Path("data/memes.parquet")
    )
    folder = ROOT / scope
    legacy = (
        BASE / "moderation.parquet"
        if scope == "catalogue"
        else folder / "prior.parquet"
    )
    prior = load(legacy)
    rows = pq.read_table(source, columns=COLUMNS).to_pylist()
    reference = {r["id"]: r for r in rows}
    if set(reference) != set(prior) or len(reference) != len(rows):
        raise ValueError("source mismatch")
    if scope == "catalogue":
        existing = load(BASE / "facets.parquet")
        if set(reference) != set(existing):
            raise ValueError("existing facets mismatch")
        for k, r in existing.items():
            if (
                reference[k]["sha256"] != r["sha256"]
                or (bucket(prior[k]) == "visible") != r["visible"]
            ):
                raise ValueError("base catalogue changed")
    cfg = read(folder / "review.config.json")
    expected = config("review", MODEL)
    if (
        any(v != cfg[k] for k, v in expected.items())
        or tuple(FIELDS["review"]) != CATEGORIES
    ):
        raise ValueError("incompatible visual screening protocol")
    if preview:
        fresh = {}
        with (folder / "review.jsonl").open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                r = json.loads(line)
                fresh[r["id"]] = r
        rows = [r for r in rows if r["id"] in fresh]
    else:
        fresh = load(folder / "review.parquet")
        if set(fresh) != set(prior):
            raise ValueError("missing or duplicate visual records")
    records = []
    for row in rows:
        k = row["id"]
        r = classify_content(row, prior[k], fresh[k])
        if r["visible"] and bucket(prior[k]) != "visible":
            raise ValueError("never restore previously blocked items")
        if r["adult"] and r["review"]:
            raise ValueError("ambiguous outcome")
        records.append(r)
    stats = summarize(records, prior, reference)
    if scope == "catalogue" and POOL.exists():
        candidates = set(read(POOL))
        within = [r for r in records if r["id"] in candidates]
        if not preview and len(within) != len(candidates):
            raise ValueError("the comparison pool belongs to a different catalogue")
        if len(within) == len(candidates):
            stats["comparison_pool"] = {
                "n": len(candidates),
                **dict(Counter(bucket(r) for r in within)),
            }
    if not preview:
        table = pa.Table.from_pylist(
            records, schema=table_schema()
        ).replace_schema_metadata(
            {
                "policy": VERSION,
                "model": cfg["model"],
                "config_hash": digest(folder / "review.config.json"),
                "judgments": digest(folder / "review.parquet"),
                "rules": digest("src/content_filter.py"),
                "prior": digest(legacy),
            }
        )
        path = folder / "moderation.parquet"
        tmp = path.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path)
        if len(pq.read_table(path, columns=["id"])) != len(rows):
            raise ValueError("bad export")
        put(
            OUT
            / ("moderation.json" if scope == "catalogue" else "moderation_demo.json"),
            stats,
        )
    else:
        put(OUT / ("moderation_" + scope + "_partial.json"), stats)
    print(scope, stats["total"], stats["transitions"], stats["adult_reasons"])
    return records, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope", choices=["catalogue", "demo", "prepare-demo"])
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    if a.scope == "prepare-demo":
        demo()
    else:
        decisions(a.scope, a.preview)
