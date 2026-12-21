"""Non-destructive inventory of the three download folders and their pHash groups."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import imagehash
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from experiments.prepare_quality import RADIUS, sha, source_files
from experiments.quality.context import BASE, OUT, ROOT, mem_manifests, put, read
from experiments.quality.encode import load
from experiments.quality.pool import SOURCES

DEST = ROOT / "inventory.parquet"


def info(pair):
    key, paths = pair
    path = paths[0][1]
    row = {
        "id": key,
        "sha256": key,
        "image_path": str(path),
        "locations": [
            {
                "folder": name,
                "filename": str(p.relative_to(Path.home() / "Downloads" / name)),
            }
            for name, p in paths
        ],
        "sources": sorted({name for name, _ in paths}),
        "copies": len(paths),
    }
    try:
        with Image.open(path) as pic:
            if pic.format != "JPEG" or max(pic.size) > 8192 or min(pic.size) < 32:
                return dict(row, status="unsupported")
            img = ImageOps.exif_transpose(pic)
            code = str(imagehash.phash(img))
            return dict(
                row, status="ok", phash=code, width=img.width, height=img.height
            )
    except (OSError, ValueError, Image.DecompressionBombError):
        return dict(row, status="decode_error")


def clusters(hashes):
    roots = list(range(len(hashes)))

    def find(k):
        while roots[k] != k:
            roots[k] = roots[roots[k]]
            k = roots[k]
        return k

    for start in range(0, len(hashes), 96):
        codes = hashes[start : start + 96]
        near = (
            np.bitwise_count(codes[:, None] ^ hashes[: start + len(codes)][None, :])
            <= RADIUS
        )
        for a, b in zip(*np.where(near), strict=True):
            i, j = start + int(a), int(b)
            if i <= j:
                continue
            u, v = find(i), find(j)
            if u != v:
                roots[max(u, v)] = min(u, v)
    return [find(i) for i in range(len(hashes))]


def build():
    by_hash = defaultdict(list)
    counts = {}
    with ThreadPoolExecutor(4) as worker:
        for folder in SOURCES:
            paths = sorted(p for p in source_files(folder) if not p.is_symlink())
            keys = list(worker.map(sha, paths))
            for k, p in zip(keys, paths, strict=True):
                by_hash[k].append((folder, p))
            counts[folder] = {"files": len(paths), "unique": len(set(keys))}
        print(counts, flush=True)
        rows = []
        for i, batch in enumerate(batched(sorted(by_hash.items()), 512)):
            rows.extend(worker.map(info, batch))
            if i % 10 == 0:
                print(len(rows), len(by_hash), flush=True)
    valid = [r for r in rows if r["status"] == "ok"]
    phashes = np.array([int(r["phash"], 16) for r in valid], dtype=np.uint64)
    group = clusters(phashes)
    print("components", len(set(group)), flush=True)
    tables = [
        pq.read_table(p, columns=["id", "phash", "sha256"]).to_pylist()
        for p in (BASE / "memes.parquet", Path("data/memes.parquet"))
    ]
    main = [r for t in tables for r in t]
    old = np.array([int(r["phash"], 16) for r in main], dtype=np.uint64)
    old_keys = {r["sha256"] for r in main}
    sizes = Counter(group)
    nearest = []
    dists = []
    for codes in batched(phashes, 96):
        distances = np.bitwise_count(
            np.array(codes, dtype=np.uint64)[:, None] ^ old[None, :]
        )
        nearest.extend(distances.argmin(1).tolist())
        dists.extend(distances.min(1).tolist())
    studies = {
        r["id"]: r["split"] for p in mem_manifests(True) for r in read(p)["items"]
    }
    studies.update(dict.fromkeys(load(ROOT / "weak/images.parquet"), "weak"))
    groups = defaultdict(set)
    origins = defaultdict(set)
    has_overlap = set()
    for i, r in enumerate(valid):
        g = group[i]
        origins[g].update(r["sources"])
        if r["id"] in studies:
            groups[g].add(studies[r["id"]])
        if dists[i] <= RADIUS:
            has_overlap.add(g)
    for i, r in enumerate(valid):
        g = group[i]
        r.update(
            component=valid[g]["id"],
            component_size=sizes[g],
            cross_source=len(origins[g]) > 1,
            nearest_archive=main[nearest[i]]["id"],
            archive_distance=dists[i],
            archive_group=g in has_overlap,
            study=studies.get(r["id"]),
            study_roles=sorted(groups.get(g, ())),
        )
    stats = {
        "sources": counts,
        "unique": len(rows),
        "valid": len(valid),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "duplicate_files": sum(r["copies"] - 1 for r in rows),
        "exact_cross_source": sum(len(r["sources"]) > 1 for r in rows),
        "exact_archive": len(old_keys & by_hash.keys()),
        "phash_radius": RADIUS,
        "components": len(sizes),
        "repeated_components": sum(size > 1 for size in sizes.values()),
        "largest_component": max(sizes.values()),
        "mixed_components": sum(len(s) > 1 for s in origins.values()),
        "near_archive": sum(d <= RADIUS for d in dists),
        "study_cross_role_groups": sum(len(s) > 1 for s in groups.values()),
        "study_near_archive": sum(
            dists[i] <= RADIUS for i, r in enumerate(valid) if r["id"] in studies
        ),
        "study_indirect_overlap": len(groups.keys() & has_overlap),
        "studied": len(studies),
    }
    tmp = DEST.with_suffix(".tmp")
    # Some broken files lack image fields. Collect all fields even if the first row is corrupt.
    columns = sorted({k for r in rows for k in r})
    pq.write_table(
        pa.table({k: [r.get(k) for r in rows] for k in columns}),
        tmp,
        compression="zstd",
    )
    tmp.replace(DEST)
    put(OUT / "inventory.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    build()
