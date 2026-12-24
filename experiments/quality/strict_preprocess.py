"""Time uncached OCR and NSFWJS on a private JSONL sample with .ocr-fresh/bin/python."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def detect(rows, folder):
    from src import moderation

    start = perf_counter()
    previous = moderation.WORK
    try:
        moderation.WORK = folder
        scores = moderation.screen(rows)
    finally:
        moderation.WORK = previous
    return scores, perf_counter() - start, moderation.WEIGHTS


def run(source, output, report):
    start = perf_counter()
    if len({path.resolve() for path in (source, output, report)}) != 3:
        raise ValueError("Select distinct input, output and report paths")
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cpus = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0, cpus)
    from src import ocr

    fingerprint = ocr.file_hash(source)
    with source.open() as stream:
        rows = [json.loads(line) for line in stream]
    for field in ("id", "sha256"):
        if not rows or len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"Expected nonempty sample with unique {field}")
    if any(ocr.file_hash(r["image_path"]) != r["sha256"] for r in rows):
        raise ValueError("Source image has changed")
    config = ocr.describe(
        argparse.Namespace(
            detector="v5_mobile",
            model="cyr_small",
            mode="original",
            limit=768,
            threads=2,
            workers=1,
            batch=8,
            device="cpu",
        )
    )
    variant = "v5_mobile_cyr_small_original_768_cpu"
    output.parent.mkdir(exist_ok=True, parents=True)
    report.parent.mkdir(exist_ok=True, parents=True)
    # One fresh directory per run prevents an old NSFWJS cache skewing timing.
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        ocr.init_engine(config)
        ready = perf_counter()
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(detect, rows, folder)
            for row in rows:
                res = ocr.infer((row["id"], row["image_path"], config["mode"], variant))
                for key in ("ocr_raw", "ocr_confidence", "ocr_status", "ocr_variant"):
                    row[key] = res[key]
            ocr_s = perf_counter() - ready
            scores, vision_s, weights = job.result()
        elapsed = perf_counter() - ready
        pending = folder / "preprocessed.jsonl"
        with pending.open("w") as stream:
            for row in rows:
                v = scores[row["sha256"]]
                row.update(vision=v, vision_status="ok", risk_score=v[1] + v[3] + v[4])
                stream.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )
        if fingerprint != ocr.file_hash(source) or any(
            ocr.file_hash(r["image_path"]) != r["sha256"] for r in rows
        ):
            raise ValueError("Input changed during preprocessing")
        pending.replace(output)
    stats = {
        "rows": len(rows),
        "input_sha256": fingerprint,
        "output_sha256": ocr.file_hash(output),
        "cpus": cpus,
        "ocr_config": config,
        "ocr_status": dict(Counter(r["ocr_status"] for r in rows)),
        "vision_weights_sha256": weights,
        "startup_s": ready - start,
        "ocr_s": ocr_s,
        "vision_s": vision_s,
        "parallel_s": elapsed,
        "parallel_s_per_image": elapsed / len(rows),
        "wall_s": perf_counter() - start,
    }
    tmp = report.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    tmp.replace(report)
    print(f"{len(rows)} images in {stats['wall_s']:.2f}s", stats["ocr_status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/private/strict_pilot/preprocessed.jsonl"),
    )
    parser.add_argument(
        "--report", type=Path, default=Path("results/strict_pilot/preprocess.json")
    )
    args = parser.parse_args()
    run(args.input, args.output, args.report)
