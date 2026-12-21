"""Prepare a larger, development-only weak supervision study on the three local folders."""

import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.prepare_quality import order, reason
from experiments.quality.catalogue import signatures
from experiments.quality.context import OUT, ROOT, digest, mem_manifests, put, read
from experiments.quality.encode import load
from src import moderation

RAW = ROOT / "expanded_input"
READY = ROOT / "expanded"
EXPERIMENT = OUT / "expanded_protocol.json"


def choose(rows):
    seen = set()
    for r in sorted(rows, key=lambda x: order(x["id"], "new-weak-pool")):
        if (
            r["status"] != "ok"
            or r["archive_group"]
            or r["cross_source"]
            or set(r["study_roles"]) - {"weak"}
            or min(r["width"], r["height"]) < 200
            or max(r["width"], r["height"]) > 5000
            or r["component"] in seen
        ):
            continue
        seen.add(r["component"])
        yield {
            "id": r["id"],
            "sha256": r["sha256"],
            "image_path": r["image_path"],
            "source": r["sources"][0],
        }


def verify(row):
    p = Path(row["image_path"])
    if p.is_symlink() or digest(p) != row["sha256"] or row["id"] != row["sha256"]:
        raise ValueError("input changed")


def run():
    RAW.mkdir(mode=0o700, exist_ok=True)
    READY.mkdir(mode=0o700, exist_ok=True)
    inventory = ROOT / "inventory.parquet"
    put(
        EXPERIMENT,
        {
            "source": digest(inventory),
            "before": digest(OUT / "frozen.json"),
            "protocol": "Separate exploratory comparison on the original development set only",
            "target": "funny",
            "source_weight": [0.1, 0.25],
            "estimators": [
                "baseline",
                "weak_light",
                "weak_mix",
                "weak_nish",
                "weak_cat",
                "source_score",
                "stacked_source",
                "whitened",
                "whitened_weak",
            ],
            "selection": "None. Do not revise frozen predictions or rescore the holdout.",
            "unrated_controls": "memachh only as unlabeled domain, never as humor negatives",
            "dedup": {"phash_group": 8, "mistral": 0.90, "nf4": 0.94},
        },
        lock=True,
    )
    rows = list(choose(load(inventory).values()))
    study = {r["id"] for m in mem_manifests(True) for r in read(m)["items"]}
    if any(r["id"] in study for r in rows):
        raise ValueError("prior experiment overlap")
    print("input", Counter(r["source"] for r in rows), flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(verify, rows))
    pq.write_table(pa.Table.from_pylist(rows), RAW / "images.parquet")
    old = moderation.WORK
    try:
        moderation.WORK = RAW
        scores = moderation.screen(rows)
    finally:
        moderation.WORK = old
    print("NSFWJS", len(scores), flush=True)
    ocr_env = os.environ.copy()
    ocr_env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            ".ocr-fresh/bin/python",
            "src/ocr.py",
            "--model",
            "cyr_small",
            "--limit",
            "512",
            "--workers",
            "2",
            "--threads",
            "2",
            "--input",
            RAW / "images.parquet",
            "--name",
            "ocr",
            "--output",
            RAW,
        ],
        check=True,
        env=ocr_env,
    )
    ocr = load(RAW / "ocr.parquet")
    labels = {
        signatures(r["ocr_raw"])
        for folder in ("mem", "round2")
        for k, r in load(ROOT / folder / "ocr.parquet").items()
        if k in study
    }
    stats = Counter()
    eligible = []
    for row in rows:
        k = row["id"]
        record = ocr[k]
        exclusion = reason(record, scores[k])
        text = signatures(record["ocr_raw"])
        if not exclusion and text in labels:
            exclusion = "duplicate_text"
        stats[(row["source"], exclusion or "kept")] += 1
        if not exclusion:
            eligible.append(row)
            labels.add(text)
    print("candidates", Counter(x["source"] for x in eligible), flush=True)
    pq.write_table(pa.Table.from_pylist(eligible), READY / "images.parquet")
    pq.write_table(
        pa.Table.from_pylist([ocr[r["id"]] for r in eligible]), READY / "ocr.parquet"
    )
    put(
        OUT / "expanded_input.json",
        {
            name: {k: val for (src, k), val in stats.items() if src == name}
            for name in sorted({r["source"] for r in rows})
        },
    )


if __name__ == "__main__":
    run()
