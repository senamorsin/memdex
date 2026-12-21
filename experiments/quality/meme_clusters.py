"""Private, reproducible visual clustering of the active four-source release."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.quality.context import digest, put, read
from src.final_catalogue import CURRENT

OUT = Path("results/meme_labels")
BASE = Path("artifacts/embeddings/mistral/full")
FIELDS = ["id", "sha256", "image_path", "ocr_raw"]


def catalogue():
    manifest = read(CURRENT / "manifest.json")
    for name in ("extra.parquet", "mistral.npy"):
        if digest(CURRENT / name) != manifest["files"][name]:
            raise ValueError(f"Stale {name}")
    eligible = read(CURRENT.parent / "audit.json")["reasons"]
    base = {
        row["id"]: row
        for row in pq.read_table(
            "data/full/indexed.parquet", columns=FIELDS
        ).to_pylist()
        if eligible.get(row["sha256"]) == "selected"
    }
    ids = read(BASE / "ids.json")
    order = [i for i, key in enumerate(ids) if key in base]
    extra = pq.read_table(CURRENT / "extra.parquet", columns=FIELDS).to_pylist()
    rows = [base[ids[i]] for i in order] + extra
    summary = read(CURRENT / "selection.json")["summary"]
    if (
        len(rows) != summary["total"]
        or len(base) != summary["public"]["base"]
        or len({r["id"] for r in rows}) != len(rows)
        or {r["sha256"] for r in rows}
        != {k for k, v in eligible.items() if v == "selected"}
    ):
        raise ValueError("Selected IDs differ from the release")
    x = np.concatenate(
        [
            np.load(BASE / "vectors.npy", mmap_mode="r")[order],
            np.load(CURRENT / "mistral.npy"),
        ]
    )
    if x.shape != (len(rows), 1024) or not np.allclose(
        np.linalg.norm(x, axis=1), 1, atol=1e-3
    ):
        raise ValueError("Invalid visual embeddings")
    return rows, x


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def groups(x, count=200, steps=32):
    """Spherical k-means on centered images. Leave labels to the reviewer."""
    rng = np.random.default_rng(42)
    data = unit(x - x.mean(axis=0))
    centers = data[rng.choice(len(data), count, replace=False)]
    last = None
    for _ in range(steps):
        scores = data @ centers.T
        assignments = scores.argmax(axis=1)
        if np.array_equal(last, assignments):
            break
        last = assignments
        centers = unit(
            np.stack(
                [
                    data[assignments == i].mean(axis=0)
                    if np.any(assignments == i)
                    else centers[i]
                    for i in range(count)
                ]
            )
        )
    strength = scores.max(axis=1)
    return [
        idx[np.argsort(-strength[idx], kind="stable")].tolist()
        for i in range(count)
        if (idx := np.flatnonzero(assignments == i)).size
    ]


def fingerprint(rows, groups):
    return hashlib.sha256(
        json.dumps([[rows[i]["sha256"] for i in g] for g in groups]).encode()
    ).hexdigest()


def checked(rows):
    saved = read(OUT / "clusters.json")
    clusters = saved["groups"]
    if sorted(i for group in clusters for i in group) != list(
        range(len(rows))
    ) or saved["fingerprint"] != fingerprint(rows, clusters):
        raise ValueError("Stale clusters")
    return clusters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    os.umask(0o077)
    rows, x = catalogue()
    clusters = groups(x, args.count)
    stamp = fingerprint(rows, clusters)
    put(OUT / "clusters.json", {"fingerprint": stamp, "groups": clusters}, lock=True)
    print(len(rows), len(clusters), stamp)


if __name__ == "__main__":
    main()
