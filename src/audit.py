"""Integrity checks, channel completeness, and Drive/validation overlap."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def inspect(scope):
    root = Path("artifacts/indexes") / scope
    meta = json.loads((root / "meta.json").read_text())
    path = Path(meta["file"])
    fields = [
        "id",
        "image_path",
        "sha256",
        "phash",
        "ocr_status",
        "vlm_status",
        "ocr_raw",
        "language",
    ]
    rows = pq.read_table(path, columns=fields).to_pylist()
    ids = {r["id"] for r in rows}
    assert len(rows) == len(ids) == meta["count"]
    assert len({r["sha256"] for r in rows}) == len(rows)
    checks = {}
    work = [(channel, Path(meta["vectors"]) / channel, False) for channel in meta["fields"]]
    if "canonical" in meta:
        work.extend(
            (channel, Path(meta["canonical"]["vectors"]) / channel, True)
            for channel in meta["fields"]
        )
    for channel, folder, canonical in work:
        mat = np.load(folder / "vectors.npy", mmap_mode="r")
        keys = json.loads((folder / "ids.json").read_text())
        assert len(keys) == len(set(keys)) == len(mat) and set(keys) <= ids
        assert mat.dtype == np.float32 and np.allclose(np.linalg.norm(mat, axis=1), 1, atol=2e-6)
        if channel == "ocr":
            assert set(keys) == {r["id"] for r in rows if (r["ocr_raw"] or "").strip()}
        name = channel + "_embedding"
        if mat.shape[1] != 1024:
            name += "_" + meta["model"]
        pos = dict(zip(keys, range(len(keys))))
        for batch in pq.ParquetFile(path).iter_batches(256, columns=["id", name]):
            for i, id in enumerate(batch[0].to_pylist()):
                value = batch[1][i]
                if id in pos:
                    assert np.array_equal(mat[pos[id]], value.values.to_numpy())
                else:
                    assert not value.is_valid
        if canonical:
            assert mat.shape[1] == 1024
        checks[("canonical_" if canonical else "") + channel] = list(mat.shape)
    for r in rows:
        assert Path(r["image_path"]).is_file()
    from collections import Counter

    stats = {
        field: dict(Counter(r[field] or "null" for r in rows))
        for field in ("language", "ocr_status", "vlm_status")
    }
    stats["vectors"] = checks
    if scope == "full":
        val = pq.read_table("data/memes.parquet", columns=["id", "sha256", "phash"]).to_pylist()
        hashes = {r["sha256"] for r in val}
        shared = [r["id"] for r in rows if r["sha256"] in hashes]
        ph = np.array([int(r["phash"], 16) for r in val], dtype=np.uint64)
        others = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
        near = np.bitwise_count(others[:, None] ^ ph).min(axis=1) <= 5
        stats.update(shared_sha=len(shared), near_validation=int(near.sum()))
        # A separate exclusion list protects the held-out family in future training.
        # All of the reviewed images remain searchable.
        with Path("experiments/drive_overlap.csv").open() as f:
            reviewed = list(csv.DictReader(f))
        flags = {s["drive_id"]: s for s in reviewed}
        assert set(flags) <= ids
        excluded = []
        for r in pq.read_table(
            "data/full/sources.parquet", columns=["id", "canonical_id"]
        ).to_pylist():
            ref = flags.get(r["canonical_id"])
            if ref:
                excluded.append(dict(r, validation_id=ref["validation_id"], reason=ref["review"]))
        pq.write_table(pa.Table.from_pylist(excluded), "data/full/training_exclusions.parquet")
        stats.update(reviewed_overlaps=len(flags), excluded_sources=len(excluded))
        assert ids == set(
            pq.read_table("data/full/memes.parquet", columns=["id"])["id"].to_pylist()
        )
    (root / "audit.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope")
    inspect(p.parse_args().scope)
