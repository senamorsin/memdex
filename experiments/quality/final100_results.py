"""Rebuild the published aggregate and per-item table from verified final100 ballots."""

import csv
import hashlib
import io
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image

from experiments.quality import final100_run as run
from experiments.quality.final100_review import BLOCKS, check_vote, load
from experiments.quality.final100_topics import GROUPS
from src.flux_bridge import build_scene

PUBLISHED = Path(__file__).with_name("final100")
TIMINGS = ("idea_s", "translation_s", "queue_s", "render_s", "total_s")


def check_translations(root, rows):
    """Keep the optional text-only diagnostic separate from the three scores."""
    folder = root / "translation"
    if not folder.exists():
        return
    expected = set()
    for row in rows:
        if row["status"] != "done" or not row["translated"]:
            continue
        idx = row["index"]
        path = folder / f"{idx:03}.json"
        expected.add(path)
        vote = load(path)
        data = json.dumps([idx, row["prompt"], row["candidate"]]).encode()
        if (
            vote["index"] != idx
            or vote["input"] != hashlib.sha256(data).hexdigest()
            or vote["label"] not in {"equivalent", "minor", "material"}
            or not 1 <= len(vote["evidence"].split()) <= 18
        ):
            raise ValueError(f"Invalid translation review for {idx}")
        row["translation_label"] = vote["label"]
        row["translation_evidence"] = vote["evidence"]
    if expected != set(folder.glob("*.json")):
        raise ValueError("Unexpected translation reviews")


def verify_png(path):
    with Image.open(path, formats=["PNG"]) as img:
        if img.size != (768, 768) or img.is_animated or img.mode != "RGB":
            raise ValueError(f"Bad format {path}")
        img.verify()
    with Image.open(path) as img:
        img.load()


def check_completed(root, row):
    i = row["index"]
    for suffix in ("", "-bg"):
        verify_png(root / f"{i:03}{suffix}.png")
    if row["flux_sha256"] == row["final_sha256"]:
        raise ValueError(f"No caption visible on {i}")
    expected = build_scene(
        row["candidate"] if row["translated"] else row["prompt"], run.STYLE
    )
    if row["flux_prompt"] != expected:
        raise ValueError(f"Wrong worker instruction for {i}")
    if any(not math.isfinite(row[k]) or row[k] < 0 for k in TIMINGS):
        raise ValueError(f"Invalid timings for {i}")
    if abs(row["total_s"] - sum(row[k] for k in TIMINGS[:-1])) > 0.001:
        raise ValueError(f"Inconsistent total for {i}")
    row["scores"] = {task: check_vote(root, row, task) for task in BLOCKS}


def read(root):
    meta = load(root / "manifest.json")
    if (
        meta.get("revision") != run.REVISION
        or meta["topics"] != run.plan()
        or not meta.get("finished")
        or meta.get("script_sha256")
        != hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("Incomplete or changed run")
    rows = []
    accepted = Counter()
    for entry in meta["topics"]:
        path = root / f"{entry['index']:03}.json"
        g = entry["group"]
        if accepted[g] == run.PER_GROUP:
            if path.exists():
                raise ValueError(f"Unexpected reserve attempt {path}")
            continue
        row = load(path)
        if any(row[k] != v for k, v in entry.items()):
            raise ValueError(f"Row metadata changed in {path}")
        if row["status"] == "done":
            check_completed(root, row)
            accepted[g] += 1
        elif row["status"] != "failed" or not row.get("error"):
            raise ValueError(f"Unfinished item {path}")
        rows.append(row)
    if any(accepted[g] != run.PER_GROUP for g in GROUPS):
        raise ValueError("Unbalanced sample")
    if len(list(root.glob("[0-9][0-9][0-9].json"))) != len(rows):
        raise ValueError("Unexpected rows")
    if len(list((root / "assistant").glob("*.json"))) != sum(accepted.values()) * len(
        BLOCKS
    ):
        raise ValueError("Unexpected number of votes")
    check_translations(root, rows)
    return meta, rows


def distribution(values):
    counts = Counter(values)
    n = len(values)
    if not n or set(counts) - {0, 1, 2}:
        raise ValueError("Missing or invalid scores")
    points = sum(values)
    return {
        "n": n,
        "counts_0_1_2": [counts[i] for i in range(3)],
        "points": points,
        "maximum": 2 * n,
        "mean": round(points / n, 5),
        "points_pct": round(points * 50 / n, 3),
        "full_pct": round(100 * counts[2] / n, 3),
    }


def seconds(values):
    """Use the nearest rank for p95 and the midpoint median for even samples."""
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}
    return {
        "n": len(ordered),
        "min": ordered[0],
        "p50": round(statistics.median(ordered), 4),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max": ordered[-1],
        "mean": round(statistics.mean(ordered), 4),
    }


def quality(rows):
    by_task = {t: [r["scores"][t]["score"] for r in rows] for t in BLOCKS}
    triplets = list(zip(*by_task.values(), strict=True))
    return {
        "n": len(rows),
        "by_task": {task: distribution(scores) for task, scores in by_task.items()},
        "pooled": distribution([s for scores in by_task.values() for s in scores]),
        "all_three_full": sum(min(x) == 2 for x in triplets),
        "all_three_nonzero": sum(min(x) > 0 for x in triplets),
    }


def transition(rows, source, target="final"):
    table = [[0] * 3 for _ in range(3)]
    for row in rows:
        scores = row["scores"]
        table[scores[source]["score"]][scores[target]["score"]] += 1
    return table


def summarize(meta, rows):
    done = [r for r in rows if r["status"] == "done"]
    base = [r for r in done if not r["reserve"]]
    failed = [r for r in rows if r["status"] == "failed"]
    duration = (
        datetime.fromisoformat(meta["finished"])
        - datetime.fromisoformat(meta["started"])
    ).total_seconds()
    approvals = [
        r
        for r in done
        if r["scores"]["idea"]["score"] == 2 and r["scores"]["flux"]["score"] == 2
    ]
    attempts = [sum(call["task"] == "meme" for call in r["llm"]) for r in done]
    return {
        "generator_revision": meta["revision"],
        "generator": "Memdex · Gemma 4 12B · FLUX 3 Image Klein · comic 768x768",
        "review": "ChatGPT · one isolated review per task and item · original Russian scene for flux",
        "started_utc": meta["started"],
        "finished_utc": meta["finished"],
        "batch_wall_s": round(duration, 3),
        "completed_per_hour": round(len(done) * 3600 / duration, 2),
        "attempts": len(rows),
        "completed": len(done),
        "success_pct": round(100 * len(done) / len(rows), 3),
        "main_attempts": sum(not r["reserve"] for r in rows),
        "main_completed": len(base),
        "replacements": [r["index"] for r in done if r["reserve"]],
        "failure_counts": dict(Counter(r["error"] for r in failed)),
        "failed": [
            {k: r[k] for k in ("index", "topic", "group", "reserve", "error")}
            for r in failed
        ],
        "all_completed": quality(done),
        "original_successes_only": quality(base),
        "by_group": {g: quality([r for r in done if r["group"] == g]) for g in GROUPS},
        "idea_to_final_0_1_2": transition(done, "idea"),
        "flux_to_final_0_1_2": transition(done, "flux"),
        "perfect_idea_and_background": len(approvals),
        "translated": sum(r["translated"] for r in done),
        "translation_audit": dict(
            Counter(r["translation_label"] for r in done if "translation_label" in r)
        ),
        "llm_requests_all_attempts": dict(
            Counter(
                call["model"] + "_" + call["task"] for r in rows for call in r["llm"]
            )
        ),
        "idea_http_calls_distribution_completed": dict(
            sorted(Counter(attempts).items())
        ),
        "latency_seconds_completed": {
            key: seconds(r[key] for r in done) for key in TIMINGS
        },
        "render_seconds_by_worker": {
            key: seconds(r["render_s"] for r in done if r["worker"] == key)
            for key in ("primary", "reserve")
        },
        "latency_seconds_failed": {
            key: seconds(r[key] for r in failed if key in r) for key in TIMINGS[:-1]
        },
    }


def safe_cell(item):
    if isinstance(item, str) and item.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + item
    return item


def export_csv(path, rows):
    plain = [
        "index",
        "group",
        "reserve",
        "status",
        "error",
        "topic",
        "prompt",
        "caption",
        "translated",
        "flux_prompt",
        "worker",
        *TIMINGS,
        "started",
        "finished",
        "final_sha256",
        "flux_sha256",
        "translation_label",
        "translation_evidence",
    ]
    keys = [key for t in BLOCKS for key in (t + "_score", t + "_evidence")]
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*plain, "idea_http_calls", "translation_http_calls", *keys])
    for row in rows:
        values = [row.get(k, "") for k in plain]
        values.extend(
            sum(c["task"] == task for c in row["llm"]) for task in ("meme", "scene")
        )
        for t in BLOCKS:
            score = row.get("scores", {}).get(t, {})
            values.extend((score.get("score", ""), score.get("evidence", "")))
        writer.writerow([safe_cell(v) for v in values])
    run.store(path, out.getvalue().encode("utf-8-sig"))


if __name__ == "__main__":
    from experiments.quality.final100_gallery import export

    meta, rows = read(run.ROOT)
    summary = summarize(meta, rows)
    PUBLISHED.mkdir(exist_ok=True)
    run.store(PUBLISHED / "metrics.json", summary)
    export_csv(PUBLISHED / "items.csv", rows)
    export(run.ROOT, [r for r in rows if r["status"] == "done"])
    print("Verified", summary["completed"], "of", summary["attempts"], "attempts")
