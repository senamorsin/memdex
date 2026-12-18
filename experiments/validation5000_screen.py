"""Screen candidate images with a local NSFWJS classifier before export."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from experiments.validation5000_queries import ROOT, WORK, eligible

MODEL = WORK / "nsfwjs/model_quantized.onnx"
REVISION = "38708a81164d44faab3e6fd4c9f2543db5ddf473"
THRESHOLD = 0.4


def pixels(row):
    with Image.open(row["image_path"]) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = im.resize((224, 224), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32) / np.float32(255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10800)
    args = parser.parse_args()
    candidates = {row["id"]: row for row, _ in list(eligible())[: args.limit]}
    base = {
        row["id"]: row for row in pq.read_table(ROOT / "images.parquet").to_pylist()
    }
    reviews = pq.read_table(ROOT / "queries_in_progress.parquet")["target_meme_id"]
    for ident in reviews.to_pylist():
        candidates.setdefault(ident, base[ident])

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(MODEL), options, providers=["CPUExecutionProvider"]
    )
    entry = model.get_inputs()[0].name
    scores_path = WORK / "image_screen.jsonl"
    cached = {}
    if scores_path.exists():
        for line in scores_path.read_text().splitlines():
            row = json.loads(line)
            cached[row["id"]] = row
    todo = [row for ident, row in candidates.items() if ident not in cached]
    with (
        scores_path.open("a", encoding="utf-8", buffering=1) as output,
        ThreadPoolExecutor(4) as executor,
    ):
        for index, batch in enumerate(batched(todo, 16), 1):
            batch_pixels = np.stack(list(executor.map(pixels, batch)))
            probs = model.run(None, {entry: batch_pixels})[0]
            if probs.shape != (len(batch), 5) or not np.allclose(
                probs.sum(1), 1, atol=1e-3
            ):
                raise ValueError("Unexpected NSFWJS output")
            # Class order matches the upstream NSFWJS model.
            risks = probs[:, [1, 3, 4]].sum(1)
            for row, risk in zip(batch, risks, strict=True):
                screened = {"id": row["id"], "risk_score": float(risk)}
                output.write(json.dumps(screened) + "\n")
                cached[row["id"]] = screened
            if index % 64 == 0:
                print(f"{len(cached)}/{len(candidates)} images screened", flush=True)

    reject = [row for row in cached.values() if row["risk_score"] >= THRESHOLD]
    with (WORK / "exclude_nsfwjs.jsonl").open("w", encoding="utf-8") as output:
        for row in reject:
            output.write(json.dumps({"id": row["id"], "verdict": "reject"}) + "\n")
    stats = {
        "scanned": len(cached),
        "excluded": len(reject),
        "threshold": THRESHOLD,
        "release": f"https://huggingface.co/Sunxyw/nsfwjs-onnx/tree/{REVISION}",
        "sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
    }
    (WORK / "image_screen.stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()
