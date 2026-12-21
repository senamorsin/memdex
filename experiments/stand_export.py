"""Export a standalone, screened slice for performance tests on a different host."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src import clearance, duplicates, facets, final_catalogue, watermark_filter

BASE = Path("data/full/indexed.parquet")
IMAGE = Path("artifacts/embeddings/mistral/full")
NF = Path("artifacts/embeddings/full/nf4")
PROFILE = Path("experiments/fusion_frozen.json")
LABELS = final_catalogue.CURRENT / "labels.parquet"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def public():
    # Use the same ID groups, holds and release checks as the full server.
    cleared = clearance.screened(clearance.overlay("full"), BASE)
    unique = pq.read_table(duplicates.UNIQUE)
    ids = pq.read_table(BASE, columns=["id", "sha256"]).to_pylist()
    aliases, _, texts = duplicates.validate(unique, ids)
    for row in unique.select(["id", "reported"]).to_pylist():
        if row["reported"] is not False:
            cleared.pop(row["id"], None)
    gallery = facets.Catalogue(
        facets.PATH, [r["id"] for r in ids], cleared=cleared, aliases=aliases
    )
    if not watermark_filter.PATH.is_file():
        raise ValueError("No current scan")
    watermark_filter.apply(gallery, cleared)
    release = final_catalogue.load(gallery, cleared, BASE)
    if release is None:
        raise ValueError("No active release")
    gallery.exclude(release.excluded)
    gallery.items.update(dict.fromkeys(release.records))
    cleared.update(release.hashes)
    fields = [
        "id",
        "image_path",
        "ocr_raw",
        "caption",
        "meaning",
        "language",
        "tags",
        "use_cases",
    ]
    rows = {
        r["id"]: r
        for r in pq.read_table(BASE, columns=fields).to_pylist()
        if r["id"] in gallery.items
    }
    for key, row in rows.items():
        row["ocr_raw"] = texts[key]
    rows.update(release.records)
    gallery.add_labels(LABELS, cleared, rows)
    if gallery.items.keys() != rows.keys() or not LABELS.exists():
        raise ValueError("Release and labels disagree")
    return release, gallery, cleared, rows


def export(dest, count, cap):
    if count < 100:
        raise ValueError("Need at least 100 items")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    images = dest / "images"
    images.mkdir()
    release, gallery, cleared, rows = public()
    eligible = [
        k
        for k, r in rows.items()
        if not cap or Path(r["image_path"]).stat().st_size <= cap
    ]
    random.Random(42).shuffle(eligible)
    front = json.loads(Path("experiments/showcase.json").read_text())
    ids = list(dict.fromkeys([k for k in front if k in rows] + eligible))[:count]
    if len(ids) != count:
        raise ValueError("Fewer eligible cards than requested")
    chosen = set(ids)
    labels = pq.read_table(LABELS)
    labels = labels.filter(pa.array([x in chosen for x in labels["id"].to_pylist()]))
    pq.write_table(labels, dest / "labels.parquet", compression="zstd")
    records, tags = [], []
    for key in ids:
        r = rows[key]
        path = Path(r["image_path"])
        if path.is_symlink() or not path.is_file():
            raise ValueError("Not a regular image")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != cleared[key]:
            raise ValueError("Changed image")
        suffix = path.suffix.lower()
        if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
            raise ValueError("Unknown format")
        name = digest + suffix
        (images / name).write_bytes(data)
        records.append(
            dict(
                id=key,
                image=name,
                sha256=digest,
                **{
                    f: r.get(f)
                    for f in (
                        "ocr_raw",
                        "caption",
                        "meaning",
                        "language",
                        "tags",
                        "use_cases",
                    )
                },
            )
        )
        tags.append(
            {
                "id": key,
                "visible": True,
                "review": None,
                **{f: gallery.items[key].get(f) for f in facets.TAGS},
            }
        )
    (dest / "records.json").write_text(json.dumps(records, ensure_ascii=False))
    pq.write_table(
        pa.Table.from_pylist(tags), dest / "facets.parquet", compression="zstd"
    )
    for name, folder, model in [
        ("image", IMAGE, "mistral"),
        ("nf_ocr", NF / "ocr", "nf4"),
        ("nf_desc", NF / "desc", "nf4_desc"),
        ("nf_caption", NF / "caption", "nf4_desc"),
    ]:
        keys, mat = release.channel(
            json.loads((folder / "ids.json").read_text()),
            np.load(folder / "vectors.npy", mmap_mode="r"),
            model,
            partial=name in {"nf_ocr", "nf_caption"},
        )
        keep = [i for i, k in enumerate(keys) if k in chosen]
        (dest / (name + ".json")).write_text(json.dumps([keys[i] for i in keep]))
        np.save(dest / name, mat[keep], allow_pickle=False)
    files = {p.name: sha(p) for p in dest.iterdir() if p.is_file()}
    manifest = {
        "version": 1,
        "count": count,
        "source_count": len(rows),
        "profile": sha(PROFILE),
        "selection_cap": cap,
        "files": files,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        "Approved cards",
        count,
        "of",
        len(rows),
        "manifest",
        sha(dest / "manifest.json"),
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--cap", type=int, default=30000)
    args = parser.parse_args()
    export(args.dest, args.count, args.cap)
