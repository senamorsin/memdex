"""Diagnostic post-filter sweep and interleaved v5-mobile timing on dev only."""
import argparse
import json
from pathlib import Path
import random

from src.ocr import infer, init_engine
from src.ocr_metrics import aggregate, score_one, write_csv

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("results/ocr")


def rows(path, ids):
    return pq.read_table(path, filters=[("id", "in", list(ids))]).to_pylist()


def ablate(ids):
    refs = {r["id"]: r["text"] or "" for r in rows("data/ocr_ground_truth.parquet", ids)}
    out = []
    for path in sorted(ROOT.glob("v*.parquet")):
        predictions = rows(path, ids)
        assert len(predictions) == len(ids)
        for threshold in (0, 0.5, 0.7, 0.8):
            scores = []
            for r in predictions:
                text = " ".join(b["text"] for b in r["ocr_blocks"] if b["confidence"] >= threshold)
                scores.append(score_one(r["id"], refs[r["id"]], {**r, "ocr_raw": text}))
            out.append(dict(variant=path.stem, threshold=threshold, **aggregate(scores)))
    write_csv(ROOT / "confidence_dev.csv", out)


def timed(ids):
    cfg = json.loads((ROOT / "v5_mobile_original_512_cpu.json").read_text())
    init_engine(cfg)
    modes = ["original", "contrast", "upscale", "sharpen"]
    baseline = {mode: {r["id"]: r["ocr_raw"] for r in rows(ROOT / f"v5_mobile_{mode}_512_cpu.parquet", ids)}
                for mode in modes}
    jobs = rows("data/memes.parquet", ids)
    rng = random.Random(2026)
    rng.shuffle(jobs)
    report = []
    for job in jobs:
        rng.shuffle(modes)
        for mode in modes:
            r = infer((job["id"], job["image_path"], mode, "timing"))
            if r["ocr_status"] == "error":
                raise RuntimeError(r["ocr_error"])
            report.append(dict(id=job["id"], mode=mode, ms=r["ocr_ms"],
                               unchanged=r["ocr_raw"] == baseline[mode][job["id"]]))
    write_csv(ROOT / "timing_dev.csv", report)
    for mode in sorted(modes):
        t = [r["ms"] for r in report if r["mode"] == mode]
        print(mode, "mean, median, p95", np.mean(t), np.median(t), np.percentile(t, 95))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timing", action="store_true")
    args = p.parse_args()
    dev = {r["target_meme_id"] for r in pq.read_table("data/queries.parquet", columns=["target_meme_id"],
                                                       filters=[("split", "=", "dev")]).to_pylist()}
    ablate(dev)
    if args.timing:
        timed(dev)
