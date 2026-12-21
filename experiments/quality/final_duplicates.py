"""Verify direct external-to-external and external-to-archive copies on CPU."""

import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import batched
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality.context import digest, put
from src import duplicates as dup
from src.watermarks import clean_caption, repeated_marks

INVENTORY = Path("data/quality_v1/inventory.parquet")
ARCHIVE = Path("data/full/indexed.parquet")
RECORDS = Path("data/final/input/records.parquet")
OUTPUT = Path("data/final/duplicates.json")
REPORT = Path("results/final/duplicates.json")
FIELDS = ["sha256", "phash", "image_path"]
OCR = ["ocr_raw", "ocr_blocks"]


def visual_pairs(rows, n):
    """Only the first n rows are external. Keep one orientation of each pair."""
    hashes = np.asarray([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    pairs = set()
    for pos in range(0, n, 96):
        x = hashes[pos : min(pos + 96, n)]
        dist = np.bitwise_count(x[:, None] ^ hashes[None, pos:])
        i, j = np.triu(dist <= 8, k=1).nonzero()
        pairs.update(zip((i + pos).tolist(), (j + pos).tolist(), strict=True))
    return pairs


def text_pairs(texts, n):
    index = defaultdict(list)
    for i, text in enumerate(texts):
        if len(text) >= 12:
            index[text].append(i)
    return {
        (i, j)
        for ids in index.values()
        for k, i in enumerate(ids)
        if i < n
        for j in ids[k + 1 :]
    }


def measure(rows, pairs):
    import cv2 as cv

    @lru_cache(maxsize=384)
    def features(i):
        return dup.features(rows[i])

    def compare(pair):
        i, j = pair
        a, b = features(i), features(j)
        raw = cv.absdiff(
            cv.resize(a[1], (128, 128), interpolation=cv.INTER_AREA),
            cv.resize(b[1], (128, 128), interpolation=cv.INTER_AREA),
        )
        distance = (int(rows[i]["phash"], 16) ^ int(rows[j]["phash"], 16)).bit_count()
        # No joint embedding index here. Disable the embedding-only shortcut.
        return dup.Pair(
            i,
            j,
            0.0,
            distance,
            a[0],
            b[0],
            float(raw.mean()),
            int(cv.blur(raw, (8, 8)).max()),
            *(dup.align(a, b) or (0, 0, 255, 1, 255)),
        )

    results = []
    with ThreadPoolExecutor(3) as pool:
        for chunk in batched(sorted(pairs), 256):
            results.extend(pool.map(compare, chunk))
            print("Measured", len(results), "/", len(pairs), flush=True)
    features.cache_clear()
    return results


def same(pair, left, right):
    if not dup.same(pair, left, right):
        return False
    if left == right:
        return True
    # Do not let a near-verbatim setup hide a changed punchline. Different
    # readings require low local error, including for very short captions.
    return (pair.distance <= 6 and pair.mean <= 4 and pair.peak <= 18) or (
        pair.matches >= 16
        and pair.coverage >= 0.83
        and pair.error <= 5
        and pair.local_peak <= 25
        and pair.outliers <= 0.004
    )


def run():
    import cv2 as cv

    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    inventory = digest(INVENTORY)
    ext = pq.read_table(INVENTORY, columns=FIELDS).to_pylist()
    arc = pq.read_table(ARCHIVE, columns=FIELDS).to_pylist()
    rows = ext + arc
    n = len(ext)
    keys = [r["sha256"] for r in rows]
    if n != 24339 or len(set(keys)) != len(keys) or any(len(k) != 64 for k in keys):
        raise ValueError("Incomplete or overlapping inventory")
    visual = visual_pairs(rows, n)
    print("Visual candidates", len(visual), flush=True)
    pairs = measure(rows, visual)
    while not RECORDS.is_file():
        time.sleep(3)
    stamp = digest(RECORDS)
    records = pq.read_table(RECORDS, columns=FIELDS + OCR).to_pylist()
    archive = pq.read_table(ARCHIVE, columns=FIELDS + OCR).to_pylist()
    data = records + archive
    if len(records) != n or [{k: r[k] for k in FIELDS} for r in data] != rows:
        raise ValueError("OCR and image lists do not match")
    raw = [dup.signature(r["ocr_raw"]) for r in data]
    marks = repeated_marks(data)
    cleaned = [dup.signature(clean_caption(r, marks)) for r in data]
    text = text_pairs(cleaned, n) | text_pairs(raw, n)
    print("Additional OCR candidates", len(text - visual), flush=True)
    pairs.extend(measure(rows, text - visual))
    matched = sorted((p.i, p.j) for p in pairs if same(p, cleaned[p.i], cleaned[p.j]))
    if digest(INVENTORY) != inventory or digest(RECORDS) != stamp:
        raise ValueError("Inventory changed during comparison")
    put(
        OUTPUT,
        {
            "inventory_sha256": inventory,
            "records_sha256": stamp,
            "pairs": [[keys[i], keys[j]] for i, j in matched],
        },
    )
    stats = {
        "external": n,
        "archive": len(arc),
        "phash": len(visual),
        "ocr": len(text),
        "extra_ocr": len(text - visual),
        "checked": len(pairs),
        "matched": len(matched),
        "external_pairs": sum(j < n for _, j in matched),
        "archive_pairs": sum(j >= n for _, j in matched),
        "matched_ocr_only": len(set(matched) - visual),
    }
    put(REPORT, stats)
    print(stats, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-3:])
    run()
