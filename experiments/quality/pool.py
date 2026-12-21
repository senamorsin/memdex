"""Draw additional independent examples before any ratings are used."""

import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import imagehash
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from experiments.prepare_quality import RADIUS, order, reason, sha, source_files
from experiments.quality.encode import ROOT, load
from src import moderation

PILOT = Path("data/quality_pilot")
SOURCES = ("memachh", "nish_memes", "dead_cat_part1")


def inspect(pair):
    key, path = pair
    try:
        with Image.open(path) as im:
            if im.format != "JPEG" or min(im.size) < 200 or max(im.size) > 5000:
                return None
            h = str(imagehash.phash(ImageOps.exif_transpose(im)))
    except (OSError, ValueError):
        return None
    return {"id": key, "sha256": key, "image_path": str(path), "phash": h}


def sample():
    dest = ROOT / "pool"
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / "images.parquet"
    if file.exists():
        return list(load(file).values())
    known = []
    blocked = set()
    for path in (
        PILOT / "sample.parquet",
        Path("data/full/memes.parquet"),
        Path("data/memes.parquet"),
    ):
        t = pq.read_table(path, columns=["sha256", "phash"])
        blocked.update(t["sha256"].to_pylist())
        known.extend(int(h, 16) for h in t["phash"].to_pylist())
    fixed = np.array(known, dtype=np.uint64)
    seen = []
    items = []
    origins = {}
    with ThreadPoolExecutor(4) as worker:
        for name in SOURCES:
            files = [p for p in source_files(name) if not p.is_symlink()]
            for key, path in zip(worker.map(sha, files), files, strict=True):
                origins.setdefault(key, {})[name] = path
        for name, limit in zip(SOURCES, (320, 380, 650), strict=True):
            keys = [
                key
                for key, paths in origins.items()
                if key not in blocked and list(paths) == [name]
            ]
            keys.sort(key=lambda k: order(k, "pool"))
            kept = 0
            for batch in batched(keys, 64):
                for record in worker.map(
                    inspect, [(key, origins[key][name]) for key in batch]
                ):
                    if not record:
                        continue
                    h = int(record["phash"], 16)
                    if (np.bitwise_count(fixed ^ np.uint64(h)) <= RADIUS).any() or any(
                        (h ^ other).bit_count() <= RADIUS for other in seen
                    ):
                        continue
                    seen.append(h)
                    items.append(dict(record, source=name))
                    kept += 1
                    if kept == limit:
                        break
                if kept == limit:
                    break
            print(name, kept, flush=True)
    pq.write_table(pa.Table.from_pylist(items), file)
    return items


def prepare():
    rows = sample()
    folder = ROOT / "pool"
    moderation.WORK = folder
    scores = moderation.screen(rows)
    print("NSFWJS complete", flush=True)
    subprocess.run(
        [
            ".ocr-fresh/bin/python",
            "src/ocr.py",
            "--model",
            "cyr_small",
            "--limit",
            "512",
            "--workers",
            "3",
            "--threads",
            "2",
            "--input",
            folder / "images.parquet",
            "--name",
            "ocr",
            "--output",
            folder,
        ],
        check=True,
    )
    ocr = load(folder / "ocr.parquet")
    approved = {r["id"] for r in load(ROOT / "mem/images.parquet").values()}
    captions = {
        moderation.norm(r["ocr_raw"])
        for k, r in load(PILOT / "ocr.parquet").items()
        if k in approved
    }
    accepted = []
    stats = Counter()
    for row in rows:
        rec = ocr[row["id"]]
        why = reason(rec, scores[row["id"]])
        text = moderation.norm(rec["ocr_raw"])
        if text in captions:
            why = "caption"
        stats[(row["source"], why or "kept")] += 1
        if not why:
            accepted.append(row)
            captions.add(text)
    print(stats)
    for subset in ("extra", "weak"):
        dest = ROOT / subset
        dest.mkdir(exist_ok=True, parents=True)
        selected = [
            r for r in accepted if (r["source"] == "memachh") == (subset == "extra")
        ]
        if len(selected) < 60:
            raise ValueError("Not enough passing candidates")
        pq.write_table(pa.Table.from_pylist(selected), dest / "images.parquet")
        pq.write_table(
            pa.Table.from_pylist([ocr[r["id"]] for r in selected]), dest / "ocr.parquet"
        )
    (folder / "stats.json").write_text(
        json.dumps(
            {s: {k: n for (src, k), n in stats.items() if src == s} for s in SOURCES},
            indent=2,
        )
    )


if __name__ == "__main__":
    prepare()
