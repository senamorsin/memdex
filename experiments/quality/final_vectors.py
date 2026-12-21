"""Extend the final catalogue one encoder at a time, from the repository root."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow.parquet as pq

from src.embeddings import Encoder
from src.final_catalogue import DIMENSIONS as WIDTH
from src.normalize import normalize

DEFAULT = Path("data/final/current.next")
ROOT = Path("data/quality_v1")
SOURCES = ("expanded", "mem", "round2", "weak", "extra")
FIELDS = ["id", "sha256", "image_path", "ocr_raw", "caption", "meaning"]


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, values):
    """Atomic for both private checkpoints and the completed matrix."""
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        np.save(tmp, values, allow_pickle=False)
        tmp.close()
        Path(tmp.name).replace(path)


def valid(values, n, dim):
    return (
        values.shape == (n, dim)
        and values.dtype == np.float32
        and np.allclose(np.linalg.norm(values, axis=1), 1, atol=2e-5)
    )


def lookup(path, column):
    rows = pq.read_table(path, columns=["id", column]).to_pylist()
    values = {row["id"]: row[column] for row in rows}
    if len(values) != len(rows):
        raise ValueError(f"Ambiguous source IDs in {path}")
    return values


def reuse(rows, model, output):
    """Join through each source's own IDs. Stored NPZ order can differ from Parquet."""
    image = model == "mistral"
    stem = "mistral_image" if image else model + "_ocr"
    wanted = {}
    for i, row in enumerate(rows):
        if image or normalize(row["ocr_raw"]):
            key = row["sha256"], None if image else row["ocr_raw"]
            wanted.setdefault(key, []).append(i)
    found = np.zeros(len(rows), dtype=bool)
    for name in SOURCES:
        base = ROOT / name
        path = base / (stem + ".npz")
        if not wanted or not path.is_file():
            continue
        hashes = lookup(base / "images.parquet", "sha256")
        texts = {} if image else lookup(base / "ocr.parquet", "ocr_raw")
        with np.load(path, allow_pickle=False) as source:
            ids = source["ids"].tolist()
            if len(set(ids)) != len(ids):
                raise ValueError(f"Ambiguous vector IDs in {path}")
            keys = [(hashes.get(k), texts.get(k)) for k in ids]
            if wanted.keys().isdisjoint(keys):
                continue
            matrix = source["X"]
        if matrix.shape != (len(ids), output.shape[1]) or matrix.dtype != np.float32:
            continue
        for j, key in enumerate(keys):
            if key in wanted and valid(matrix[j : j + 1], 1, output.shape[1]):
                matches = wanted.pop(key)
                output[matches] = matrix[j]
                found[matches] = True
    return np.flatnonzero(~found)


def inputs(rows, model):
    if model == "mistral":
        for i, row in enumerate(rows):
            if digest(row["image_path"]) != row["sha256"]:
                raise ValueError(f"Image hash mismatch at row {i}")
        return [r["image_path"] for r in rows]
    # The release supplies short captions only for the description channel.
    # As in src.index, these are normalized and encoded in document mode.
    fields = (
        ("caption",) if model.endswith("_desc") else ("ocr_raw", "caption", "meaning")
    )
    texts = []
    for i, row in enumerate(rows):
        for key in fields:
            if normalize(row[key]):
                texts.append(row[key])
                break
        else:
            raise ValueError(f"No usable text at row {i}")
    return texts


def build(model, folder=DEFAULT, block=256, batch=None):
    if block < 1 or (batch is not None and batch < 1):
        raise ValueError("Block and batch must be positive")
    folder = Path(folder)
    manifest = folder / "extra.parquet"
    stamp = digest(manifest)
    rows = pq.read_table(manifest, columns=FIELDS).to_pylist()
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected a non-empty manifest with distinct IDs")
    image = model == "mistral"
    batch = batch or (4 if image else 32)
    values = inputs(rows, model)
    dim = WIDTH[model]
    output = np.empty((len(rows), dim), np.float32)
    missing = (
        np.arange(len(rows)) if model.endswith("_desc") else reuse(rows, model, output)
    )
    if not image and len(missing) >= 2 * batch:
        # Reduce padding by batching similarly sized texts. Checkpoints include
        # the ordered input keys, and output[indices] restores manifest order.
        lengths = [len(values[i]) for i in missing]
        missing = missing[np.argsort(lengths, kind="stable")]
    print(
        model, "reused", len(rows) - len(missing), "pending", len(missing), flush=True
    )
    cache = folder / ".vectors" / model
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    encoder = None
    for start in range(0, len(missing), block):
        indices = missing[start : start + block]
        keys = [(rows[i]["sha256"], None if image else values[i]) for i in indices]
        spec = json.dumps([1, model, dim, keys]).encode()
        path = cache / (hashlib.sha256(spec).hexdigest() + ".npy")
        try:
            part = np.load(path, allow_pickle=False)
        except (FileNotFoundError, EOFError, ValueError):
            part = None
        if part is None or not valid(part, len(indices), dim):
            if encoder is None:
                encoder = Encoder(model.removesuffix("_desc"))
            chunk = [values[i] for i in indices]
            if image:
                part = encoder.encode_images(chunk, batch=batch)
            else:
                part = encoder.encode(
                    [normalize(t) for t in chunk], query=False, batch=batch
                )
            if not valid(part, len(indices), dim):
                raise ValueError(f"Invalid {model} vectors at offset {start}")
            save(path, part)
        output[indices] = part
        print(model, start + len(indices), "/", len(missing), flush=True)
    if digest(manifest) != stamp or not valid(output, len(rows), dim):
        raise ValueError("Manifest changed or matrix incomplete")
    save(folder / (model + ".npy"), output)
    print(model, "ready", output.shape, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=[*WIDTH, "all"], default="all")
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args(argv)
    if args.model != "all":
        build(args.model, args.folder, args.block, args.batch)
        return
    # NF4 pins a different Transformers ABI. Do not retain imports or GPU allocations.
    for model in WIDTH:
        cmd = [sys.executable, "-m", "experiments.quality.final_vectors", model]
        cmd.extend(["--folder", str(args.folder), "--block", str(args.block)])
        if args.batch is not None:
            cmd.extend(["--batch", str(args.batch)])
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        if model.removesuffix("_desc") == "nf4":
            env["PYTHONPATH"] = str(Path(".nf4-libs").resolve())
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    main()
