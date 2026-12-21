"""Build and validate a reversible release without writing to the archive or studies."""

import argparse
import hashlib
import os
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality import (
    final_duplicates as pairs,
)
from experiments.quality import (
    final_editorial as editorial,
)
from experiments.quality import (
    final_screen as screen,
)
from experiments.quality import (
    participants,
    watermark_scan,
)
from experiments.quality.context import DATABASE, digest, put, read
from experiments.quality.context import ROOT as STUDY
from src import duplicates, watermark_filter
from src import final_catalogue as catalogue
from src.content_filter import CATEGORIES, judge_valid

NEXT = catalogue.CURRENT.with_suffix(".next")
PRIORITY = ("base", "nish_memes", "dead_cat_part1", "memachh")
REPORT = screen.LOG / "summary.json"


def originals():
    rows = watermark_scan.public_rows()
    approved = {r["id"]: r["sha256"] for r in rows}
    keys = watermark_filter.exclusions(read(watermark_filter.PATH), approved)
    return rows, {k: v for k, v in approved.items() if k not in keys}


def previous_holds():
    """Only carry forward content holds. Votes on humor never veto a card."""
    with closing(
        sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        blocked = {
            k
            for (k,) in db.execute(
                "SELECT id FROM votes WHERE answer='flag' UNION SELECT id FROM hidden_gallery"
            )
        }
    for name in ("mem", "round2"):
        blocked.update(
            k for k, r in participants.checks(name).items() if not r["visible"]
        )
    for row in pq.read_table(STUDY / "weak/review.parquet").to_pylist():
        if not judge_valid(row, row) or any(row[c] for c in CATEGORIES):
            blocked.add(row["sha256"])
    return blocked


def screen_rows(rows, reviews, blocked):
    holds = {}
    for key, row in rows.items():
        first = screen.precheck(row)
        if first:
            holds[key] = first
            continue
        review = reviews.get(key, {})
        if review.get("id") != key or review.get("fingerprint") != screen.key_for(row):
            raise ValueError("Incomplete screening")
        if review.get("error"):
            holds[key] = "incomplete"
        elif not screen.decide(row, review)["visible"]:
            holds[key] = "review"
        elif key in blocked:
            holds[key] = "previous"
        else:
            row["caption"] = review["caption"]
    return holds


def components(keys, edges):
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in edges:
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    groups = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)
    return list(groups.values())


def source(row):
    return min(row["sources"], key=PRIORITY.index)


def resolve(sources, groups, holds, marked, rejected, pixels):
    """Safety applies to a whole copy group. Only two sources have editorial rules."""
    if any(
        sources[k] not in ("base", "memachh") for k in marked.keys() | rejected.keys()
    ):
        raise ValueError("Protected source received an editorial decision")
    reasons = {}
    for group in groups:
        if any(k in holds for k in group):
            reasons.update(dict.fromkeys(group, "safety"))
            continue
        # A re-encoded copy must not undo an editorial exclusion in the other feed.
        vote = next((rejected[k] for k in group if k in rejected), None)
        logo = any(k in marked for k in group)
        choices = []
        for k in group:
            if sources[k] in ("base", "memachh") and (logo or vote):
                reasons[k] = (
                    "watermark" if k in marked else rejected.get(k)
                ) or "editorial_copy"
            else:
                choices.append(k)
        if choices:
            winner = min(
                choices,
                key=lambda k: (PRIORITY.index(sources[k]), -pixels.get(k, 0), k),
            )
            for k in choices:
                reasons[k] = "selected" if k == winner else "duplicate"
    if reasons.keys() != sources.keys():
        raise ValueError("Incomplete selection")
    return reasons


def duplicate_groups(external):
    verified = read(pairs.OUTPUT)
    if verified["records_sha256"] != digest(pairs.RECORDS) or verified[
        "inventory_sha256"
    ] != digest(pairs.INVENTORY):
        raise ValueError("Stale duplicate decisions")
    indexed = pq.read_table(pairs.ARCHIVE, columns=["id", "sha256"]).to_pylist()
    _, archive, _ = duplicates.validate(pq.read_table(duplicates.UNIQUE), indexed)
    if archive.keys() & external.keys():
        raise ValueError("Overlapping archive")
    edges = []
    for a, b in verified["pairs"]:
        if a not in external or (b not in external and b not in archive) or a == b:
            raise ValueError("Invalid copy relation")
        edges.append((a, archive.get(b, b)))
    sources = {
        **dict.fromkeys(sorted(set(archive.values())), "base"),
        **{k: source(r) for k, r in external.items()},
    }
    return sources, components(sources, edges)


def copy_record(row):
    key = row["sha256"]
    folder = source(row)
    path = catalogue.IMAGES / folder / f"{key}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        data = Path(row["image_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != key:
            raise ValueError("Image changed before copy")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    catalogue.image_bytes(path, key)
    raw = row["ocr_raw"] or ""
    lang = (
        "ru"
        if re.search("[а-яё]", raw, re.IGNORECASE)
        else "en"
        if re.search("[a-z]", raw, re.IGNORECASE)
        else None
    )
    return {
        "id": "ext-" + key,
        "sha256": key,
        "source": folder,
        "image_path": str(path),
        "ocr_raw": row["ocr_raw"],
        "caption": row["caption"],
        "meaning": None,
        "language": lang,
        "visible": True,
        "adult": None,
        "review": None,
        "adult_evidence": None,
    }


def prepare():
    if catalogue.CURRENT.exists():
        raise ValueError("An active release already exists")
    NEXT.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(pairs.RECORDS)
    rows = {r["sha256"]: r for r in table.to_pylist()}
    if not rows or len(rows) != table.num_rows:
        raise ValueError("Invalid input table")
    sources, groups = duplicate_groups(rows)
    previous = previous_holds()
    holds = screen_rows(rows, screen.reviewed(), previous)
    print("External screening holds", dict(Counter(holds.values())), flush=True)
    original, public = originals()
    safe = {r["sha256"] for r in original}
    base_marked = safe - set(public.values())
    for k, s in sources.items():
        if s == "base" and (k not in safe or k in previous):
            holds[k] = "original"
    passed = {
        k for group in groups if not any(k in holds for k in group) for k in group
    }
    targets = {k: r for k, r in rows.items() if k in passed and sources[k] == "memachh"}
    base_rejections = editorial.archive(public)
    marks, votes = editorial.memach(targets, original)
    all_marks = {**dict.fromkeys(base_marked, "base"), **marks}
    all_votes = {**base_rejections, **votes}
    reasons = resolve(
        sources,
        groups,
        holds,
        all_marks,
        all_votes,
        {k: r["width"] * r["height"] for k, r in rows.items()},
    )
    selected = {k for k, v in reasons.items() if v == "selected"}
    if not selected <= passed:
        raise ValueError("Invalid safety selection")
    counts = {
        s: dict(Counter(reasons[k] for k in sources if sources[k] == s))
        for s in PRIORITY
    }
    summary = {
        "sources": counts,
        "public": {s: counts[s]["selected"] for s in PRIORITY},
        "total": len(selected),
        "previous": len(public),
        "removed_from_previous": dict(
            Counter(reasons[k] for k in public.values() if k not in selected)
        ),
        "input_copies": sum(r["copies"] - 1 for r in rows.values()),
        "memach_marks": dict(Counter(marks.values())),
        "memach_questions": dict(Counter(votes.values())),
        "base_questions": dict(Counter(base_rejections.values())),
        "screen_holds": dict(Counter(holds.values())),
    }
    print(summary, flush=True)
    with ThreadPoolExecutor(4) as pool:
        extra = list(
            pool.map(copy_record, (rows[k] for k in sorted(rows.keys() & selected)))
        )
    path = NEXT / "extra.parquet"
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(extra), tmp, compression="zstd")
    tmp.replace(path)
    put(
        NEXT / "selection.json",
        {
            "snapshot": watermark_filter.snapshot(public),
            "base_excluded": sorted(k for k, v in public.items() if v not in selected),
            "rows": digest(path),
            "review": digest(screen.location()),
            "previous_holds": sorted(previous),
            "summary": summary,
        },
    )
    put(
        screen.ROOT / "audit.json",
        {
            "reasons": reasons,
            "marked": all_marks,
            "rejected": all_votes,
            "holds": holds,
        },
    )
    put(REPORT, summary)


def publish():
    state = read(NEXT / "selection.json")
    _, public = originals()
    if (
        catalogue.CURRENT.exists()
        or state["rows"] != digest(NEXT / "extra.parquet")
        or digest(screen.location()) != state["review"]
        or sorted(previous_holds()) != state["previous_holds"]
    ):
        raise ValueError("Changed inputs or active release")
    manifest = {
        "version": 2,
        "snapshot": state["snapshot"],
        "base_excluded": state["base_excluded"],
        "files": {name: digest(NEXT / name) for name in sorted(catalogue.FILES)},
    }
    put(NEXT / "manifest.json", manifest)
    release = catalogue.load(SimpleNamespace(items=public), public, pairs.ARCHIVE, NEXT)
    if (
        release.counts != state["summary"]["public"]
        or sum(release.counts.values()) != state["summary"]["total"]
    ):
        raise ValueError("Inconsistent counts")
    NEXT.rename(catalogue.CURRENT)
    print("Published", release.counts, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "publish"])
    args = parser.parse_args()
    (prepare if args.step == "prepare" else publish)()
