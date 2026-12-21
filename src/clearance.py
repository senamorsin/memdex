"""Restrict a search catalogue to the independently screened subset."""

import hashlib
import os
from pathlib import Path

import pyarrow.parquet as pq

from src.content_filter import VERSION
from src.post_screen import REVISION

ROOT = Path("data/quality_v1")


def enabled():
    choice = os.environ.get("MEMDEX_CONTENT_FILTER", "0")
    if choice not in ("0", "1"):
        raise ValueError("MEMDEX_CONTENT_FILTER must be 0 or 1")
    return choice == "1"


def overlay(scope):
    if scope not in ("full", "validation"):
        raise ValueError("Unknown collection")
    folder = ROOT / ("catalogue" if scope == "full" else "demo")
    post = folder / "screened.parquet"
    return post if post.exists() else folder / "moderation.parquet"


def screened(path, source, *, age_only=None):
    """Fail closed on mismatched versions, missing hashes or partial exports."""
    path = Path(path)
    expected = pq.read_table(source, columns=["id", "sha256"]).to_pylist()
    ids = {r["id"]: r["sha256"] for r in expected}
    if not ids or len(ids) != len(expected):
        raise ValueError("Invalid source identifiers")
    columns = [
        "id",
        "sha256",
        "version",
        "adult",
        "adult_evidence",
        "review",
        "visible",
    ]
    table = pq.read_table(path, columns=columns)
    metadata = table.schema.metadata or {}
    if metadata.get(b"policy") != VERSION.encode():
        raise ValueError("Unexpected screening version")
    with Path(__file__).with_name("content_filter.py").open("rb") as f:
        rules = hashlib.file_digest(f, "sha256").hexdigest()
    if metadata.get(b"rules") != rules.encode():
        raise ValueError("Screening rules changed. Rebuild the overlay.")
    if path.name == "screened.parquet":
        with Path(__file__).with_name("post_screen.py").open("rb") as f:
            post = hashlib.file_digest(f, "sha256").hexdigest()
        with path.with_name("moderation.parquet").open("rb") as f:
            original = hashlib.file_digest(f, "sha256").hexdigest()
        if (
            metadata.get(b"followup") != REVISION.encode()
            or metadata.get(b"secondary_rules") != post.encode()
            or metadata.get(b"original") != original.encode()
        ):
            raise ValueError("Rebuild the post-audit screening file")
    cleared = {}
    outstanding = set(ids)
    for r in table.to_pylist():
        key = r["id"]
        if key not in outstanding or r["version"] != VERSION or ids[key] != r["sha256"]:
            raise ValueError("Mismatch between screening and source images")
        outstanding.remove(key)
        if (
            r["visible"] is True
            and r["adult"] is None
            and not r["adult_evidence"]
            and not r["review"]
        ):
            cleared[key] = ids[key]
        elif (
            age_only is not None
            and r["visible"] is False
            and r["adult"] is True
            and r["adult_evidence"]
            and not r["review"]
        ):
            age_only[key] = ids[key]
    if outstanding:
        raise ValueError("Incomplete screening file")
    return cleared


def for_request(engine, request):
    """Only explicit adult sessions can select the expanded read-only view."""
    if request is not None and request.cookies.get("memdex_age") == "adult":
        return getattr(engine, "adult_view", engine)
    return engine


def matches(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected
    except OSError:
        return False
