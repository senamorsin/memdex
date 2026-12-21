"""Verify the optional four-source release before merging any search channels."""

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from src.watermark_filter import snapshot

CURRENT = Path("data/final/current")
IMAGES = Path("data/final/images").resolve()
SOURCES = ("memachh", "nish_memes", "dead_cat_part1")
DIMENSIONS = {
    "mistral": 1024,
    "nf4": 2048,
    "nf4_desc": 2048,
    "bge": 1024,
    "bge_desc": 1024,
}
FILES = {"extra.parquet", *(f"{name}.npy" for name in DIMENSIONS)}
TEXT = ("ocr_raw", "caption", "meaning", "language")
COLUMNS = {"id", "sha256", "source", "image_path", *TEXT, "adult", "review", "visible"}


def _file(path):
    if not path.is_file() or path.resolve(strict=True) != path.absolute():
        raise ValueError("Expected a regular file without symbolic links")


def image_bytes(path, expected):
    """Verify and return the very bytes served, including after a file replacement."""
    path = Path(path)
    parts = path.relative_to(IMAGES).parts
    if len(parts) != 2 or parts[0] not in SOURCES or parts[1] != f"{expected}.jpg":
        raise ValueError("Unexpected external image location")
    _file(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected external image digest")
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
        if getattr(image, "is_animated", False):
            raise ValueError("Expected a still image")
        return data, Image.MIME[image.format]


def _read(folder, checksums, name):
    path = folder / name
    _file(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksums[name]:
            raise ValueError("Unexpected release digest for " + name)
        stream.seek(0)
        if name == "extra.parquet":
            table = pq.ParquetFile(stream).read()
            if not COLUMNS <= set(table.column_names) or len(table.column_names) != len(
                set(table.column_names)
            ):
                raise ValueError("Missing or repeated release columns")
            return table.to_pylist()
        return np.load(stream, allow_pickle=False)


@dataclass
class Release:
    base: set
    excluded: set
    records: dict
    hashes: dict
    counts: dict
    vectors: dict

    def channel(self, keys, matrix, model, *, partial=False):
        """Subset old channels by ID and append the same ordered rows to each."""
        extra = self.vectors[model]
        if (
            matrix.shape != (len(keys), extra.shape[1])
            or len(keys) != len(set(keys))
            or (not partial and not self.base.issubset(keys))
        ):
            raise ValueError("Inconsistent original search channel")
        keep = [i for i, key in enumerate(keys) if key in self.base]
        ids = [keys[i] for i in keep] + list(self.records)
        result = np.empty((len(ids), extra.shape[1]), dtype=np.float32)
        result[: len(keep)] = matrix[keep]
        result[len(keep) :] = extra
        return ids, result


def load(catalogue, cleared, original, folder=None):
    """A missing manifest keeps the old search. A broken release stops startup."""
    folder = CURRENT if folder is None else Path(folder)
    path = folder / "manifest.json"
    if not path.exists() and not path.is_symlink():
        return None
    _file(path)
    if cleared is None:
        raise ValueError("Final release requires a screened catalogue")
    public = {key: cleared[key] for key in catalogue.items}
    manifest = json.loads(path.read_text())
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("version")) is not int
        or manifest["version"] != 2
        or manifest.get("snapshot") != snapshot(public)
    ):
        raise ValueError("Stale final release")
    excluded = manifest.get("base_excluded")
    if (
        not isinstance(excluded, list)
        or any(not isinstance(key, str) or key not in public for key in excluded)
        or len(set(excluded)) != len(excluded)
    ):
        raise ValueError("Invalid base exclusions")
    checksums = manifest.get("files")
    if not isinstance(checksums, dict) or set(checksums) != FILES:
        raise ValueError("Unexpected release files")

    # Check against every original, including retired aliases and withheld rows.
    indexed = pq.read_table(original, columns=["id", "sha256"]).to_pylist()
    old_ids = {row["id"] for row in indexed}
    old_hashes = {row["sha256"] for row in indexed}
    base = public.keys() - set(excluded)
    counts = dict.fromkeys(SOURCES, 0)
    counts["base"] = len(base)
    records, hashes = {}, {}
    for row in _read(folder, checksums, "extra.parquet"):
        key, sha, source = row["id"], row["sha256"], row["source"]
        if (
            not isinstance(sha, str)
            or not re.fullmatch("[0-9a-f]{64}", sha)
            or key != "ext-" + sha
            or sha in old_hashes
            or key in records
            or key in old_ids
            or row["visible"] is not True
            or row["adult"] is not None
            or row["review"] is not None
            or row.get("adult_evidence")
            or source not in SOURCES
            or not isinstance(row["image_path"], str)
            or row["image_path"] != str(IMAGES / source / f"{sha}.jpg")
            or any(row[k] is not None and not isinstance(row[k], str) for k in TEXT)
        ):
            raise ValueError("Invalid external identity, approval or source")
        image_bytes(row["image_path"], sha)
        # Only pass the fields consumed by retrieval and public item details.
        records[key] = {
            **{name: row[name] for name in ("id", "image_path", *TEXT)},
            "source_url": None,
            "tags": None,
            "use_cases": None,
        }
        counts[source] += 1
        hashes[key] = sha

    vectors = {}
    for model, dimension in DIMENSIONS.items():
        matrix = _read(folder, checksums, model + ".npy")
        if (
            not isinstance(matrix, np.ndarray)
            or matrix.shape != (len(records), dimension)
            or matrix.dtype.kind != "f"
            or not np.isfinite(matrix).all()
            or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-3)
        ):
            raise ValueError("Invalid release vectors for " + model)
        vectors[model] = matrix
    return Release(base, set(excluded), records, hashes, counts, vectors)
