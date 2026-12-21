"""Publish added holds separately from the policy evaluated on the OCR reference."""

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality.catalogue import POOL
from experiments.quality.context import BASE, OUT, ROOT, digest, put, read
from experiments.quality.encode import load
from experiments.quality.moderate import bucket, summarize, table_schema
from experiments.quality.reference import DIR, LABEL, LABELS, LOCK, SAMPLE
from src.clearance import screened
from src.post_screen import REVISION, restrict


def audit_flags():
    if not LOCK.is_file():
        return {}
    if not all(digest(DIR / k) == v for k, v in read(LOCK).items()):
        raise ValueError("the text review has changed")
    annotations = read(LABELS)
    return {
        row["sha256"]: [LABEL[c] for c in annotations[str(i)]]
        for i, row in enumerate(read(SAMPLE))
        if annotations[str(i)] not in ("?", "")
    }


def run(scope):
    full = scope == "catalogue"
    folder = ROOT / scope
    src = BASE / "indexed.parquet" if full else Path("data/memes.parquet")
    original = folder / "moderation.parquet"
    baseline = screened(original, src)
    initial = load(original)
    old = load(BASE / "moderation.parquet" if full else folder / "prior.parquet")
    corpus = {
        r["id"]: r
        for r in pq.read_table(
            src, columns=["id", "sha256", "ocr_raw", "language", "ocr_status"]
        ).to_pylist()
    }
    logged = audit_flags()
    output = []
    reasons = Counter()
    for k, before in initial.items():
        row = restrict(before, corpus[k]["ocr_raw"], logged.get(before["sha256"], ()))
        if row["visible"] and baseline.get(k) != row["sha256"]:
            raise ValueError("a prior hold would be lifted")
        if before["visible"] and not row["visible"]:
            reasons.update(
                {v for c in row["categories"].values() for v in c["evidence"]}
            )
        output.append(row)
    stats = summarize(output, old, corpus)
    stats["followup"] = {
        "revision": REVISION,
        "added": len(baseline) - stats["visible"],
        "causes": dict(reasons),
        "before": {
            "visible": len(baseline),
            "review": sum(bool(r["review"]) for r in initial.values()),
        },
    }
    if full and POOL.exists():
        pool = set(read(POOL))
        approved = Counter(bucket(r) for r in output if r["id"] in pool)
        if sum(approved.values()) != len(pool):
            raise ValueError("mismatched pool")
        stats["comparison_pool"] = {"n": len(pool), **approved}
    meta = pq.read_schema(original).metadata
    table = pa.Table.from_pylist(output, schema=table_schema()).replace_schema_metadata(
        {
            **meta,
            "followup": REVISION,
            "original": digest(original),
            "secondary_rules": digest("src/post_screen.py"),
            "text_review": digest(LOCK) if LOCK.is_file() else "none",
        }
    )
    path = folder / "screened.parquet"
    temp = path.with_suffix(".tmp")
    pq.write_table(table, temp, compression="zstd")
    temp.replace(path)
    if len(screened(path, src)) != stats["visible"]:
        raise ValueError("inconsistent published overlay")
    put(OUT / ("screened.json" if full else "screened_demo.json"), stats)
    print(scope, stats["visible"], stats["review"], stats["adult"], stats["followup"])


if __name__ == "__main__":
    for scope in ("catalogue", "demo"):
        run(scope)
