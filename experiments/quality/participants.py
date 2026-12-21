"""Re-check private questionnaires without changing their signed manifests or votes."""

import json
from collections import Counter

from experiments.quality.context import MANIFEST, OUT, ROOT, SECOND, digest, put, read
from experiments.quality.encode import PROFILE, load
from experiments.quality.judge import config
from src.content_filter import VERSION, classify_content
from src.moderation import WEIGHTS, classify

PERMITS = ROOT / "questionnaires.json"


def judgments(group="catalogue"):
    folder = ROOT / group
    expected = config("review")
    saved = read(folder / "review.config.json")
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ValueError("review profile changed")
    latest = {}
    with (folder / "review.jsonl").open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row["ok"]:
                latest[row["id"]] = row
    return latest


def checks(group):
    root = ROOT / group
    photos = load(root / "images.parquet")
    ocr = load(root / "ocr.parquet")
    descriptions = load(root / (PROFILE + ".parquet"))
    cache = MANIFEST.parent if group == "mem" else ROOT / "pool"
    risk = {}
    for line in (cache / f"vision-{WEIGHTS[:12]}.jsonl").read_text().splitlines():
        item = json.loads(line)
        risk[item["sha256"]] = item["scores"]
    fresh = judgments(group)
    decisions = {}
    for key, photo in photos.items():
        row = {**photo, **ocr[key], **descriptions[key]}
        if row["id"] != key or row["sha256"] != key:
            raise ValueError("wrong questionnaire image")
        decisions[key] = classify_content(row, classify(row, risk[key]), fresh.get(key))
    return decisions


def run():
    first, next_round = checks("mem"), checks("round2")
    if first.keys() & next_round.keys():
        raise ValueError("duplicate between cohorts")
    all_rows = {**first, **next_round}
    permit = {}
    stats = {}
    for manifest in (MANIFEST, SECOND):
        ids = [r["id"] for r in read(manifest)["items"]]
        approved = [key for key in ids if all_rows[key]["visible"]]
        permit[digest(manifest)] = approved
        stats[manifest.stem] = {
            "n": len(ids),
            "visible": len(approved),
            "adult": sum(bool(all_rows[k]["adult"]) for k in ids),
            "review": sum(bool(all_rows[k]["review"]) for k in ids),
            "signals": dict(
                Counter(x for k in ids for x in all_rows[k]["review"] or [])
            ),
        }
    put(
        PERMITS,
        {
            "version": VERSION,
            "rules": digest("src/content_filter.py"),
            "allowed": permit,
        },
    )
    put(OUT / "questionnaires.json", stats)
    print(stats)


if __name__ == "__main__":
    run()
