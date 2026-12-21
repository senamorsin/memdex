"""Draw blinded control cards and a disjoint, manually approved results gallery."""

import argparse
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from experiments.prepare_quality import order
from experiments.quality.catalogue import POOL, PRIORITY, PROPOSALS, SCORES, corpus
from experiments.quality.context import (
    BASE,
    CONTROL,
    DATABASE,
    FROZEN,
    MANIFEST,
    OUT,
    ROOT,
    digest,
    put,
    read,
)
from experiments.quality.encode import load
from experiments.quality.evaluate import TEST
from experiments.quality.participants import checks, judgments
from experiments.quality.train import verify_freeze
from src.content_filter import VERSION, classify_content

PRIVATE = ROOT / "transfer_private.json"
DIRECTORY = ROOT / "transfer_images"
DISPLAY = ROOT / "showcase.json"
PREVIEW = ROOT / "inspect.json"
DECISIONS = ROOT / "inspected.txt"
SIZES = {"top": 48, "random": 36, "bottom": 12, "middle": 12, "split": 12}
TRIAL = 20
DEMO = 6


def cleared(rows):
    prior = load(BASE / "moderation.parquet")
    old = load(BASE / "facets.parquet")
    fresh = judgments()
    missing = set(read(PRIORITY)) - fresh.keys()
    if missing:
        raise ValueError(f"{len(missing)} visual checks still pending")
    approved = set()
    stats = Counter()
    for k in read(PRIORITY):
        row = rows[k]
        outcome = classify_content(row, prior[k], fresh[k])
        if (
            outcome["visible"]
            and old[k]["visible"]
            and row["sha256"] == old[k]["sha256"]
        ):
            approved.add(k)
        else:
            stats.update(outcome["review"] or outcome["adult_evidence"] or ["legacy"])
    print("automatic holds", len(read(PRIORITY)) - len(approved), stats)
    return approved


def inspect(first=True):
    rows = corpus()
    safe = cleared(rows)
    candidates = []
    source = read(PROPOSALS)
    for name, ids in source.items():
        valid = [k for k in ids if k in safe]
        if first:
            valid = valid[: SIZES[name]]
        candidates.extend(valid)
    selected = sorted(candidates, key=lambda k: order(k, "inspect"))
    entries = [
        {f: rows[k][f] for f in ("id", "image_path", "sha256")} for k in selected
    ]
    put(PREVIEW, entries, lock=first)
    print("for private inspection", len(entries))


def mistakes():
    # Re-screen the original, previously reviewed pilot images with the expanded rules.
    photos = load(ROOT / "mem/images.parquet")
    verdicts = checks("mem")
    second = read(FROZEN)["second"]
    if second:
        photos.update(load(ROOT / "round2/images.parquet"))
        verdicts.update(checks("round2"))
    items = []
    for rec in read(TEST):
        k = rec["id"]
        if (
            k not in photos
            or rec["both"] is None
            or rec["both"] == int(rec["scores"][2] >= 0)
        ):
            continue
        row = photos[k]
        if not verdicts[k]["visible"]:
            continue
        items.append(
            {
                "id": k,
                "image_path": row["image_path"],
                "bucket": "miss",
                "rank": None,
                "actual": [rec["funny"], rec["current"], rec["both"]],
                "scores": rec["scores"][:3],
            }
        )
    return sorted(items, key=lambda r: -abs(r["scores"][2]))[:10]


def publish():
    verify_freeze()
    approved = set(DECISIONS.read_text().split())
    if not approved <= {r["id"] for r in read(PREVIEW)}:
        raise ValueError("unreviewed candidate")
    rows = corpus()
    safe = cleared(rows)
    accepted = approved & safe
    proposals = read(PROPOSALS)
    ranks = {k: i for i, k in enumerate(read(POOL), 1)}
    scored = load(SCORES)
    gallery = []
    selected = {}
    logs = {}
    for name, ids in proposals.items():
        approved_ids = [k for k in ids if k in accepted]
        logs[name] = len(approved_ids)
        print(name, len(approved_ids))
        if name in ("top", "random"):
            trial = approved_ids[:TRIAL]
            if len(trial) < TRIAL:
                raise ValueError("Short on trial items")
            selected.update({k: name for k in trial})
            approved_ids = approved_ids[TRIAL:]
        if name == "random":
            continue
        if len(approved_ids) < DEMO:
            raise ValueError("Not enough examples for " + name)
        for k in approved_ids[:DEMO]:
            row = rows[k]
            gallery.append(
                {
                    "id": row["sha256"],
                    "image_path": row["image_path"],
                    "bucket": name,
                    "rank": ranks[k],
                    "actual": None,
                    "scores": [scored[k][c] for c in ("funny", "current", "both")],
                }
            )
    gallery += mistakes()
    DIRECTORY.mkdir(exist_ok=True, mode=0o700)
    shown = {r["id"] for r in gallery}
    if len(shown) != len(gallery):
        raise ValueError("duplicate display image")
    keys = sorted(selected, key=lambda k: order(k, "present-to-rater"))
    if len(keys) != 2 * TRIAL:
        raise ValueError("overlap between arms")
    batch = []
    arms = {}
    for i, k in enumerate(keys):
        row = rows[k]
        key = row["sha256"]
        assert (
            key not in shown
            and key not in arms
            and key not in {r["id"] for r in read(MANIFEST)["items"]}
        )
        original = Path(row["image_path"])
        dest = DIRECTORY / f"{i:03}.jpg"
        if original.is_symlink() or digest(original) != key or dest.is_symlink():
            raise ValueError("image changed")
        if not dest.exists():
            shutil.copyfile(original, dest)
        if digest(dest) != key:
            raise ValueError("changed copy")
        batch.append({"id": key, "filename": dest.name, "split": "transfer"})
        arms[key] = {"arm": selected[k], "rank": ranks[k], "record": k}
    with closing(
        sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for key in arms:
            rec = db.execute(
                "SELECT manifest_hash FROM latest_votes WHERE id=?", (key,)
            ).fetchone()
            if rec and (not CONTROL.exists() or rec[0] != digest(CONTROL)):
                raise ValueError("previously rated transfer")
    put(CONTROL, {"version": 1, "items": batch}, lock=True)
    put(
        PRIVATE,
        {
            "arms": arms,
            "model": digest(FROZEN),
            "batch": digest(CONTROL),
            "policy": VERSION,
            "reviewed": len(read(PREVIEW)),
            "approved": logs,
            "reserve": len(proposals["top"]),
            "pool": len(ranks),
        },
        lock=True,
    )
    put(DISPLAY, gallery, lock=True)
    put(
        OUT / "transfer_protocol.json",
        {
            "n": 2 * TRIAL,
            "arm": TRIAL,
            "pool": len(ranks),
            "primary": "Fraction of two yes answers among valid paired ratings in each arm",
            "secondary": ["funny", "current"],
            "exclude": ["flag", "skip", "unknown for relevant axis"],
            "model": digest(FROZEN),
            "commitment": digest(PRIVATE),
            "gallery": digest(DISPLAY),
            "control_exclusion": len(proposals["top"]),
            "review_version": VERSION,
        },
        lock=True,
    )
    print("published", len(batch), len(gallery))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "publish"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.action == "inspect":
        inspect(not args.all)
    else:
        publish()
