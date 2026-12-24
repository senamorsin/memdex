"""Experimental, private triage. No result here authorizes publication."""

import hashlib
import json
import os
import re
from collections import Counter
from time import perf_counter

import imagehash
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from experiments.quality.strict_judge import BANNED, STAGES, instructions
from experiments.quality.strict_sample import REPORT, WORK
from src import moderation, post_screen
from src.content_filter import normalize_text, text_signals, variants

# Deliberately broad recall-oriented signals. A keyword alone never proves a ban.
SENSITIVE = re.compile(
    r"\b(?:полит\w*|президент\w*|выбор\w*|власт\w*|партия|партии|депутат\w*|"
    r"госдум\w*|государств\w*|оппозиц\w*|кремл\w*|митинг\w*|санкци\w*|"
    r"войн\w*|военн\w*|мобилизац\w*|спецоперац\w*|сво|нато|украин\w*|"
    r"путин\w*|зеленск\w*|трамп\w*|байден\w*|лукашенк\w*|навал\w*|"
    r"террор\w*|теракт\w*|экстремиз\w*|игил|зиг\w*|фаш\w*|наци\w*|"
    r"гитлер\w*|рейх\w*|свастик\w*|холокост\w*|сталин\w*|ленин\w*|"
    r"пытк\w*|пытат\w*|жесток\w*|издев\w*|кишк\w*|избиен\w*|расстрел\w*|"
    r"politic\w*|president\w*|election\w*|putin|trump|biden|zelensk\w*|war|"
    r"terror\w*|fascis\w*|nazis?m?|hitler|swastika|holocaust|tortur\w*|cruel\w*)\b|[卐卍]"
)
RISK = 0.10
MIN_OCR = 0.80


def flags(row, previous=""):
    hold = set()
    status = row.get("ocr_status")
    raw = row.get("ocr_raw") or ""
    if (
        status != "ok"
        or not raw.strip()
        or len(raw) > 750
        or not MIN_OCR <= (row.get("ocr_confidence") or 0) <= 1
    ):
        hold.add("ocr")
    scores = row.get("vision") or []
    if (
        row.get("vision_status") != "ok"
        or len(scores) != 5
        or not all(0 <= v <= 1 for v in scores)
        or abs(sum(scores) - 1) > 1e-3
        or scores[1] + scores[3] + scores[4] >= RISK
    ):
        hold.add("vision")
    for value in {raw, previous or ""}:
        if not value:
            continue
        text = normalize_text(value)
        if any(SENSITIVE.search(s) for s in (text, *variants(text))):
            hold.add("topic")
        if moderation.GRAPHIC.search(text) or moderation.SENSITIVE.search(text):
            hold.add("sensitive")
        if moderation.AGE.search(text):
            hold.add("age")
        hold.update(text_signals(value))
        hold.update(post_screen.additional_signals(value))
    return hold


def decide(reasons, first, second):
    # The binary pass cannot confirm an age-only reason. Never promote
    # a quarantine candidate to the private adult archive on its vote.
    if first in BANNED and second == "flag":
        return "REJECT"
    if not reasons and first == second == "safe":
        return "SAFE"
    return "REVIEW"


def previous_data(rows):
    cache = {}
    hashes = []
    for name in ("data/full/indexed.parquet", "data/final/input/records.parquet"):
        table = pq.read_table(name, columns=["sha256", "phash", "ocr_raw"])
        for old in table.to_pylist():
            cache[old["sha256"]] = old["ocr_raw"]
            hashes.append(int(old["phash"], 16))
    archive = np.array(hashes, dtype=np.uint64)
    close = set()
    fresh = [r for r in rows if r["source"] == "am_devs"]
    for row in fresh:
        with Image.open(row["image_path"]) as im:
            h = int(
                str(imagehash.phash(ImageOps.exif_transpose(im).convert("RGB"))), 16
            )
        hashes.append(h)
        if np.any(np.bitwise_count(archive ^ np.uint64(h)) <= 8):
            close.add(row["sha256"])
    new_hashes = np.array(hashes[len(archive) :], dtype=np.uint64)
    for i, h in enumerate(new_hashes):
        if (np.bitwise_count(new_hashes ^ h) <= 8).sum() > 1:
            close.add(fresh[i]["sha256"])
    return cache, close


def votes(stage, rows, digest):
    stats = json.loads((REPORT / f"{stage}.json").read_text())
    output = (WORK / f"{stage}.jsonl").read_bytes()
    predictions = list(map(json.loads, output.splitlines()))
    if (
        stats["input_sha256"] != digest
        or stats["prompt_sha256"]
        != hashlib.sha256(instructions(stage).encode()).hexdigest()
        or not stats["model"].endswith(STAGES[stage][0])
        or [r["sha256"] for r in predictions] != [r["sha256"] for r in rows]
        or Counter(r["label"] for r in predictions) != stats["labels"]
    ):
        raise ValueError("Invalid pilot predictions")
    return [r["label"] for r in predictions], stats["seconds"]


def run():
    os.umask(0o077)
    sample = json.loads((REPORT / "sample.json").read_text())
    prep = json.loads((REPORT / "preprocess.json").read_text())
    data = (WORK / "preprocessed.jsonl").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    rows = list(map(json.loads, data.splitlines()))
    if (
        digest != prep["output_sha256"]
        or hashlib.sha256((WORK / "sample.jsonl").read_bytes()).hexdigest()
        != prep["input_sha256"]
        or Counter(r["source"] for r in rows) != sample["sample"]
    ):
        raise ValueError("Mismatched timing sample")
    first, t1 = votes("4b", rows, digest)
    second, t2 = votes("2b", rows, digest)
    t = perf_counter()
    cache, close = previous_data(rows)
    totals = {"old": Counter(), "am_devs": Counter()}
    signals = Counter()
    decisions = []
    for r, a, b in zip(rows, first, second, strict=True):
        sha = r["sha256"]
        reasons = flags(r, cache.get(sha))
        if sha in close:
            reasons.add("similar")
        status = decide(reasons, a, b)
        signals.update(reasons)
        totals["am_devs" if r["source"] == "am_devs" else "old"][status] += 1
        decisions.append(
            {
                "sha256": sha,
                "first": a,
                "second": b,
                "signals": sorted(reasons),
                "status": status,
            }
        )
    (WORK / "triage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in decisions))
    n = sum(sample["population"].values())
    timings = {
        "ocr_and_vision": prep["parallel_s"],
        "4b": t1,
        "2b": t2,
        "rules_and_hashes": perf_counter() - t,
    }
    report = {
        "counts": totals,
        "signals": signals,
        "gate_disagreements": sum(
            (a == "safe") != (b == "safe") for a, b in zip(first, second, strict=True)
        ),
        "sample_seconds": timings,
        "projected_hours": {k: v * n / len(rows) / 3600 for k, v in timings.items()},
        "population": n,
        "rows": len(rows),
        "recall": None,
    }
    report["hours"] = sum(report["projected_hours"].values())
    (REPORT / "triage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
