"""Reconcile the local inventory and prepare private OCR and vision inputs on CPU."""

import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.prepare_quality import DOWNLOADS, sha
from experiments.quality.context import ROOT, digest, put
from experiments.quality.pool import SOURCES
from src import moderation

INVENTORY = ROOT / "inventory.parquet"
OUT = Path("data/final/input")
REPORT = Path("results/final/input.json")
CACHES = (ROOT / "expanded_input", ROOT / "pool", Path("data/quality_pilot"))
VISION = f"vision-{moderation.WEIGHTS[:12]}.jsonl"
CLASSES = ["drawing", "hentai", "neutral", "porn", "sexy"]


def verify(rows, root=DOWNLOADS, folders=SOURCES):
    expected = {}
    seen = set()
    for row in rows:
        key = row["sha256"]
        if row["id"] != key or key in seen:
            raise ValueError("Invalid or duplicate inventory identity")
        seen.add(key)
        paths = []
        for loc in row["locations"]:
            folder, relative = loc["folder"], Path(loc["filename"])
            if (
                folder not in folders
                or relative.is_absolute()
                or ".." in relative.parts
            ):
                raise ValueError("Invalid inventory location")
            path = root / folder / relative
            if path in expected or path.resolve() != path:
                raise ValueError("Unexpected alias or repeated inventory path")
            expected[path] = key
            paths.append(path)
        if (
            row["copies"] != len(paths)
            or Path(row["image_path"]) not in paths
            or sorted({x["folder"] for x in row["locations"]}) != row["sources"]
        ):
            raise ValueError("Inconsistent source metadata")
    found = {p for name in folders for p in (root / name).rglob("*.jpg") if p.is_file()}
    if expected.keys() != found:
        raise ValueError("Inventory locations differ from source folders")
    with ThreadPoolExecutor(max_workers=4) as pool:
        if any(
            a != b
            for a, b in zip(pool.map(sha, expected), expected.values(), strict=True)
        ):
            raise ValueError("Source digest mismatch")
    return len(expected)


def vision_cache(path):
    out = {}
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                entry = json.loads(line)
                scores = np.asarray(entry["scores"], dtype=float)
                if (
                    scores.shape != (5,)
                    or not np.isfinite(scores).all()
                    or np.any((scores < 0) | (scores > 1))
                    or abs(scores.sum() - 1) > 1e-3
                ):
                    raise ValueError("Invalid vision probabilities")
                out[entry["sha256"]] = scores.tolist()
    return out


def add_ocr(ocr, item, origin):
    """Prefer the primary OCR, except when an alternate read recovered missing text."""
    key = item["id"]
    prior = ocr.get(key)
    if prior and (prior["ocr_status"] != "no_text" or item["ocr_status"] != "ok"):
        return
    ocr[key] = dict(
        item,
        ocr_origin=origin,
        ocr_fallback_from=(prior["ocr_origin"] + ":no_text") if prior else None,
    )


def caches():
    ocr, vision = {}, {}
    for folder in CACHES:
        path = folder / (
            "sample.parquet" if folder.name == "quality_pilot" else "images.parquet"
        )
        refs = pq.read_table(path, columns=["id", "sha256"]).to_pylist()
        expected = {r["id"] for r in refs if r["id"] == r["sha256"]}
        records = pq.read_table(folder / "ocr.parquet").to_pylist()
        if (
            len(expected) != len(refs)
            or len(records) != len(refs)
            or {r["id"] for r in records} != expected
        ):
            raise ValueError("Mismatched cache identities")
        for r in records:
            if r["ocr_status"] in ("ok", "no_text"):
                add_ocr(ocr, r, folder.name)
        for key, scores in vision_cache(folder / VISION).items():
            if key in expected:
                vision.setdefault(key, (scores, folder.name))
    return ocr, vision


def save(table, target):
    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)


def publish(rows, ocr, vision, path):
    enriched = []
    for row in rows:
        key = row["id"]
        if ocr[key]["id"] != key:
            raise ValueError("Mismatched OCR identity")
        scores, origin = vision[key]
        enriched.append(
            {
                **row,
                **ocr[key],
                "vision": scores,
                "vision_origin": origin,
                "vision_status": "ok",
            }
        )
    table = pa.Table.from_pylist(enriched)
    for field in ("ocr_error", "ocr_fallback_from"):
        table = table.set_column(
            table.schema.get_field_index(field), field, table[field].cast(pa.string())
        )
    save(
        table.replace_schema_metadata(
            {
                "vision_classes": json.dumps(CLASSES),
                "vision_weights_sha256": moderation.WEIGHTS,
            }
        ),
        path,
    )


def start_ocr(pending):
    path = OUT / "pending.parquet"
    save(
        pa.Table.from_pylist(
            [
                {field: r[field] for field in ("id", "sha256", "image_path")}
                for r in pending
            ]
        ),
        path,
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    with REPORT.with_name("input_ocr.log").open("a") as log:
        return subprocess.Popen(
            [
                ".ocr-fresh/bin/python",
                "src/ocr.py",
                "--model",
                "cyr_small",
                "--limit",
                "512",
                "--workers",
                "2",
                "--threads",
                "2",
                "--device",
                "cpu",
                "--input",
                path,
                "--name",
                "ocr",
                "--output",
                OUT,
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def run():
    os.umask(0o077)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    OUT.mkdir(parents=True, mode=0o700, exist_ok=True)
    REPORT.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    source = digest(INVENTORY)
    rows = pq.read_table(INVENTORY).to_pylist()
    if len(rows) != 24339:
        raise ValueError("Unexpected inventory length")
    checked = verify(rows)
    print("Verified", checked, "files", len(rows), "records", flush=True)
    ocr, vision = caches()
    pending_ocr = [r for r in rows if r["id"] not in ocr]
    pending_vision = [r for r in rows if r["id"] not in vision]
    ready = [r for r in rows if r["id"] in ocr and r["id"] in vision]
    print(
        "Reused",
        len(ready),
        "pending OCR",
        len(pending_ocr),
        "vision",
        len(pending_vision),
        flush=True,
    )
    job = start_ocr(pending_ocr) if pending_ocr else None
    try:
        publish(ready, ocr, vision, OUT / "staging.parquet")
        old = moderation.WORK
        try:
            moderation.WORK = OUT
            moderation.screen(pending_vision)
        finally:
            moderation.WORK = old
        vision.update(
            {
                k: (v, "fresh")
                for k, v in vision_cache(OUT / VISION).items()
                if k not in vision
            }
        )
        print("Vision complete", len(vision), flush=True)
    finally:
        if job is not None and job.wait() != 0:
            raise RuntimeError("CPU OCR failed, see private input log")
    if pending_ocr:
        records = pq.read_table(OUT / "ocr.parquet").to_pylist()
        if [r["id"] for r in records] != [r["id"] for r in pending_ocr]:
            raise ValueError("Mismatched new OCR identities")
        for record in records:
            add_ocr(ocr, record, "fresh")
    if (
        source != digest(INVENTORY)
        or set(ocr) != set(vision)
        or set(ocr) != {r["id"] for r in rows}
    ):
        raise ValueError("Incomplete final input caches")
    target = OUT / "records.parquet"
    publish(rows, ocr, vision, target)
    stats = {
        "inventory_sha256": source,
        "records_sha256": digest(target),
        "rows": len(rows),
        "verified_files": checked,
        "reuse": len(ready),
        "new_ocr": len(pending_ocr),
        "new_vision": len(pending_vision),
        "ocr_status": dict(Counter(r["ocr_status"] for r in ocr.values())),
        "ocr_origin": dict(Counter(r["ocr_origin"] for r in ocr.values())),
        "ocr_fallbacks": sum(r["ocr_fallback_from"] is not None for r in ocr.values()),
        "ocr_variant": dict(Counter(r["ocr_variant"] for r in ocr.values())),
        "vision_classes": CLASSES,
        "vision_weights_sha256": moderation.WEIGHTS,
        "vision_origin": dict(Counter(v[1] for v in vision.values())),
        "status": dict(Counter(r["status"] for r in rows)),
    }
    put(REPORT, stats)
    print("Done", stats["rows"], stats["ocr_status"], flush=True)


if __name__ == "__main__":
    run()
