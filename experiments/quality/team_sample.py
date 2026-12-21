"""Prepare and verify one private, blinded draw for five independent raters."""

import hashlib
import json
import os
import random
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from experiments.quality.context import (
    BASE,
    CONTROL,
    DATABASE,
    SECOND,
    digest,
    read,
)
from experiments.quality.context import (
    MANIFEST as PILOT,
)
from src.clearance import overlay, screened

MANIFEST = Path("data/quality_team/manifest.json")
RATERS, SHARED, PERSONAL = 5, 100, 100
TOTAL = SHARED + RATERS * PERSONAL
CONTACT = re.compile(r"@|(?:\d\W*){7}|https?\b|www\.|\.(?:ru|com|me)\b", re.IGNORECASE)


def _excluded():
    from experiments.quality.results import hidden
    from experiments.quality.transfer import DECISIONS, DISPLAY, PREVIEW

    with closing(
        sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        blocked = hidden(db)
    for path in (PILOT, SECOND, CONTROL):
        blocked.update(r["id"] for r in read(path)["items"])
    blocked.update(r["id"] for r in read(DISPLAY))
    approved = set(DECISIONS.read_text().split())
    blocked.update(r["sha256"] for r in read(PREVIEW) if r["id"] not in approved)
    return blocked


def _eligible():
    from experiments.quality.adapt import V2, verified_summary

    source = BASE / "indexed.parquet"
    gate = overlay("full")
    if gate.name != "screened.parquet":
        raise ValueError("Full post-audit screening is required")
    stamp = digest(gate)
    allowed = screened(gate, source)
    # V2 already excludes the training set and near neighbours by image and text.
    # Verify the original pool, reading only identifiers from the ranked table.
    size = verified_summary()["n_unseen"]
    rows = pq.read_table(V2 / "scores.parquet", columns=["id", "sha256"]).to_pylist()
    pool = {r["id"]: r["sha256"] for r in rows}
    if (
        len(rows) != size
        or len(pool) != size
        or len(set(pool.values())) != size
        or any(allowed.get(k) != h for k, h in pool.items())
    ):
        raise ValueError("Inconsistent screened reference pool")
    blocked = _excluded()
    risks = {
        r["id"]: r["risk_score"]
        for r in pq.read_table(
            BASE / "moderation.parquet", columns=["id", "risk_score"]
        ).to_pylist()
    }
    columns = [
        "id",
        "sha256",
        "image_path",
        "phash",
        "language",
        "ocr_status",
        "ocr_confidence",
        "ocr_raw",
        "safety_labels",
    ]
    candidates = {}
    source_rows = pq.read_table(
        source, columns=columns, filters=[("id", "in", list(pool))]
    )
    for r in source_rows.to_pylist():
        k, key = r["id"], r["sha256"]
        path = BASE / "images" / key[:2] / (key + ".jpg")
        if pool[k] != key or Path(r["image_path"]) != path:
            raise ValueError("Mismatched catalogue file")
        if (
            key not in blocked
            and r["language"] == "ru"
            and r["ocr_status"] == "ok"
            and 0.97 <= (r["ocr_confidence"] or 0) <= 1.001
            and 0 <= risks[k] < 0.005
            and r["safety_labels"]["flags"] == []
            and r["ocr_raw"]
            and not CONTACT.search(r["ocr_raw"])
        ):
            candidates[key] = (path.absolute(), int(r["phash"], 16))
    return stamp, candidates


def _valid_jpeg(path, key):
    try:
        if (
            path.resolve(strict=True) != path
            or not path.is_file()
            or path.stat().st_size > 4 * 1024 * 1024
        ):
            return False
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != key or not raw.endswith(b"\xff\xd9"):
            return False
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            if (
                image.format != "JPEG"
                or min(image.size) < 200
                or max(image.size) > 5000
            ):
                return False
            # Only a plain JFIF header. Reject comments, EXIF, XMP and thumbnails.
            if any(
                name != "APP0" or len(data) != 14 or not data.startswith(b"JFIF\0")
                for name, data in image.applist
            ):
                return False
            image.load()
        return True
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def _assign(keys, rng):
    if len(keys) != TOTAL or len(set(keys)) != TOTAL:
        raise ValueError("Expected 600 distinct images")
    people = []
    for start in range(SHARED, TOTAL, PERSONAL):
        queue = keys[:SHARED] + keys[start : start + PERSONAL]
        rng.shuffle(queue)
        people.append(queue)
    return people


def _validate(people, files, candidates):
    if (
        not isinstance(people, list)
        or len(people) != RATERS
        or not isinstance(files, dict)
        or len(files) != TOTAL
        or any(
            not isinstance(q, list)
            or len(q) != SHARED + PERSONAL
            or not all(isinstance(k, str) for k in q)
            or len(set(q)) != len(q)
            for q in people
        )
    ):
        raise ValueError("Invalid team assignments")
    counts = Counter(k for q in people for k in q)
    if counts.keys() != files.keys() or Counter(counts.values()) != {
        RATERS: SHARED,
        1: RATERS * PERSONAL,
    }:
        raise ValueError("Unexpected overlap between queues")
    seen = []
    for key, filename in files.items():
        if key not in candidates or filename != str(candidates[key][0]):
            raise ValueError("Unapproved file or mismatched path")
        h = candidates[key][1]
        if any((h ^ other).bit_count() <= 8 for other in seen):
            raise ValueError("Near-duplicate team images")
        seen.append(h)


def load_manifest():
    """Re-check eligibility and all local files before serving any queue."""
    for path in (MANIFEST.parent, MANIFEST):
        if path.is_symlink() or path.stat().st_mode & 0o077:
            raise ValueError("Expected private team data")
    data = read(MANIFEST)
    stamp, candidates = _eligible()
    if data["version"] != 1 or data["screening"] != stamp:
        raise ValueError("Team manifest or screening has changed")
    _validate(data["people"], data["files"], candidates)
    for key in data["files"]:
        if not _valid_jpeg(candidates[key][0], key):
            raise ValueError("Missing or changed team image")
    return data


def prepare():
    folder = MANIFEST.parent
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise ValueError("Expected a private team directory")
    if MANIFEST.exists() or MANIFEST.is_symlink():
        return load_manifest()
    stamp, candidates = _eligible()
    rng = random.SystemRandom()
    keys = sorted(candidates)
    rng.shuffle(keys)
    files = {}
    for key in keys:
        path, _ = candidates[key]
        if _valid_jpeg(path, key):
            files[key] = str(path)
            if len(files) == TOTAL:
                break
    people = _assign(list(files), rng)
    _validate(people, files, candidates)
    data = {"version": 1, "people": people, "files": files, "screening": stamp}
    # Publish atomically without replacing an earlier draw, even across processes.
    with tempfile.NamedTemporaryFile(mode="w", dir=folder) as temp:
        json.dump(data, temp, indent=2)
        temp.flush()
        os.link(temp.name, MANIFEST)
    return data


if __name__ == "__main__":
    batch = prepare()
    print(
        f"{len(batch['files'])} images, {RATERS} queues of {SHARED} shared + {PERSONAL} unique"
    )
