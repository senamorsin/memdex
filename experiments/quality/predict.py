"""Local prediction for new images. Reuse complete catalogue records by SHA-256 if possible."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from experiments.quality.adapt import IMAGE, V2, read_weights, verified_summary
from experiments.quality.catalogue import POOL, SCORES
from experiments.quality.context import (
    AXES,
    BASE,
    CONTROL,
    FROZEN,
    MANIFEST,
    OUT,
    ROOT,
    digest,
    embed,
    indexed,
    read,
)
from experiments.quality.encode import PROFILE, load
from experiments.quality.model import predict
from experiments.quality.train import active_fields, load_params, verify_freeze
from src import moderation
from src.clearance import overlay, screened
from src.content_filter import VERSION, classify_content
from src.post_screen import REVISION, restrict


def describe(scores, domain, gate, percentiles):
    state = (
        "withheld"
        if gate["adult"] or gate["adult_evidence"]
        else "review"
        if gate["review"]
        else "visible"
        if gate["visible"]
        else "review"
    )
    entry = {
        "sha256": gate["sha256"],
        "policy": VERSION,
        "followup": REVISION if gate.get("followup") else None,
        "content": state,
        "reasons": gate["adult_evidence"] or gate["review"] or [],
        "domain": domain,
        "experimental_quality": None,
    }
    if state == "visible" and domain == "ru_text" and scores is not None:
        if not np.isfinite(scores).all():
            raise ValueError("Invalid prediction")
        entry["experimental_quality"] = {
            axis: {
                "margin": round(float(scores[i]), 5),
                "prediction": bool(scores[i] >= 0),
                "rank_percentile": round(
                    float(100 * np.mean(percentiles[axis] < scores[i])), 1
                ),
            }
            for i, axis in enumerate(AXES)
        }
    return entry


def prepare(files):
    inputs = {}
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected an image file at {path}")
        with Image.open(path) as raw:
            if (
                raw.format not in ("JPEG", "WEBP", "PNG")
                or getattr(raw, "is_animated", False)
                or max(raw.size) > 8192
            ):
                raise ValueError(
                    f"Expected one JPEG, PNG or WebP frame smaller than 8193 px at {path}"
                )
            raw.verify()
        key = digest(path)
        inputs.setdefault(
            key, {"id": key, "sha256": key, "image_path": str(path.resolve())}
        )
    return inputs


def cached(inputs, archive, quantiles, params=None):
    selected = [k for k, item in archive.items() if item["sha256"] in inputs]
    if not selected:
        return {}
    allowed = screened(overlay("full"), BASE / "indexed.parquet")
    gates = {
        row["id"]: row
        for row in pq.read_table(
            overlay("full"),
            filters=[("id", "in", selected)],
            columns=["id", "sha256", "adult", "adult_evidence", "review", "visible"],
        ).to_pylist()
    }
    source = {
        row["id"]: row
        for row in pq.read_table(
            BASE / "indexed.parquet",
            filters=[("id", "in", selected)],
            columns=["id", "language", "ocr_raw", "ocr_status", "ocr_confidence"],
        ).to_pylist()
    }
    rescored = {}
    if params is not None:
        eligible = [
            k for k in selected if k in allowed and domain(source[k]) == "ru_text"
        ]
        if eligible:
            data = {field: indexed(field, eligible) for field in active_fields(params)}
            rescored = dict(
                zip(eligible, predict(params, data, "min_axes"), strict=True)
            )
    output = {}
    for k in selected:
        item = archive[k]
        key = item["sha256"]
        gate = gates[k]
        if key != gate["sha256"]:
            raise ValueError("catalogue hash mismatch")
        if gate["visible"] and allowed.get(k) != key:
            raise ValueError("inconsistent clearance")
        gate["followup"] = overlay("full").name == "screened.parquet"
        scores = [item[a] for a in AXES] if params is None else rescored.get(k)
        output[key] = describe(scores, domain(source[k]), gate, quantiles)
    return output


def call(args):
    env = os.environ.copy()
    # OCR and VLM run in separate environments without the study's sklearn overlay.
    env.pop("PYTHONPATH", None)
    subprocess.run(args, check=True, stdout=sys.stderr, env=env)


def fresh(batch, folder, model, quantiles, params=None):
    scope = folder.name
    pq.write_table(pa.Table.from_pylist(batch), folder / "images.parquet")
    call(
        [
            ".ocr-fresh/bin/python",
            "src/ocr.py",
            "--model",
            "cyr_small",
            "--limit",
            "512",
            "--workers",
            "1",
            "--threads",
            "2",
            "--name",
            "ocr",
            "--input",
            folder / "images.parquet",
            "--output",
            folder,
        ]
    )
    ocr = load(folder / "ocr.parquet")
    call(["bash", "experiments/quality/describe.sh", scope])
    call(["bash", "experiments/quality/judge.sh", "review", scope])
    vision = load(folder / "review.parquet")
    descriptions = load(folder / (PROFILE + ".parquet"))
    old = moderation.WORK
    try:
        moderation.WORK = folder
        with redirect_stdout(sys.stderr):
            screen = moderation.screen(batch)
    finally:
        moderation.WORK = old
    checks = {}
    eligible = []
    for row in batch:
        k = row["id"]
        r = {**row, **ocr[k], **descriptions[k]}
        prior = moderation.classify(r, screen[k])
        checks[k] = restrict(classify_content(r, prior, vision[k]), r.get("ocr_raw"))
        checks[k]["followup"] = True
        if checks[k]["visible"] and domain(r) == "ru_text":
            eligible.append(k)
    output = {}
    if eligible:
        if set(model["features"]) not in (
            {"mistral_image", "bge_ocr"},
            {"mistral_image"},
        ):
            raise ValueError("unsupported new model profile")
        for encoder, field in [("mistral", "image"), ("bge", "ocr")]:
            if f"{encoder}_{field}" not in model["features"]:
                continue
            call(
                [
                    sys.executable,
                    "-m",
                    "experiments.quality.encode",
                    scope,
                    encoder,
                    field,
                ]
            )
        data = {
            feature: embed(folder, feature, eligible) for feature in model["features"]
        }
        predictions = predict(
            load_params() if params is None else params, data, model["mode"]
        )
        output.update(zip(eligible, predictions, strict=True))
    for row in batch:
        k = row["id"]
        if digest(row["image_path"]) != k:
            raise ValueError("file changed while processing")
        output[k] = describe(output.get(k), domain(ocr[k]), checks[k], quantiles)
    return output


def domain(info):
    text = moderation.norm(info.get("ocr_raw"))
    if info.get("language", "ru") != "ru":
        return "other_language"
    if info.get("ocr_status") != "ok":
        return "no_text"
    if not 0.89 <= (info.get("ocr_confidence") or 0) <= 1.001:
        return "low_ocr"
    count = sum("а" <= c <= "я" for c in text)
    if count < 5 or count < sum("a" <= c <= "z" for c in text):
        return "other_language"
    return "ru_text"


def run(files, refresh=False, version="v1"):
    model = verify_freeze()
    inputs = prepare(files)
    stats = read(OUT / "catalogue.json")
    if stats["frozen"] != digest(FROZEN) or stats["scoring_hash"] != digest(SCORES):
        raise ValueError("Rebuild catalogue scores for this model")
    archive = load(SCORES)
    keys = read(POOL)
    if not keys or len(set(keys)) != len(keys) or len(keys) != stats["comparison_pool"]:
        raise ValueError("Missing or repeated reference examples")
    params = None
    training = set()
    reference = archive
    if version != "v1":
        folder = {"v2": V2, "image": IMAGE}[version]
        summary = verified_summary(folder)
        params = read_weights(folder)
        model = {"features": active_fields(params), "mode": "min_axes"}
        reference = load(folder / "scores.parquet")
        training = {
            row["id"] for path in (MANIFEST, CONTROL) for row in read(path)["items"]
        }
        keys = list(reference)
        if len(keys) != summary["n_unseen"] or any(
            reference[k]["sha256"] != archive[k]["sha256"]
            or reference[k]["sha256"] in training
            for k in keys
        ):
            raise ValueError("Inconsistent adaptation pool")
    quantiles = {axis: np.array([reference[k][axis] for k in keys]) for axis in AXES}
    if not all(np.isfinite(scores).all() for scores in quantiles.values()):
        raise ValueError("Invalid reference scores")
    output = cached(inputs, archive, quantiles, params)
    if refresh:
        # A re-run must never lift a catalogue restriction or expand the language domain.
        output = {
            k: v
            for k, v in output.items()
            if v["content"] != "visible" or v["domain"] != "ru_text"
        }
    new = [r for k, r in inputs.items() if k not in output]
    if new:
        with tempfile.TemporaryDirectory(prefix="predict-", dir=ROOT) as folder:
            output.update(fresh(new, Path(folder), model, quantiles, params))
    if params is not None:
        for key, result in output.items():
            result.update(model=version, in_training=key in training)
    return [
        dict(file=Path(r["image_path"]).name, **output[k]) for k, r in inputs.items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", choices=["v1", "v2", "image"], default="v1")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Recompute cached results for cleared Russian text memes",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.images, args.refresh, args.model),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
