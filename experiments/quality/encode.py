"""Frozen encoders for the pilot. Use one process per model to avoid ABI conflicts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.embeddings import Encoder
from src.normalize import normalize
from src.retrieval import doc

ROOT = Path("data/quality_v1")
PROFILE = "qwen3vl4_q4_balanced_cyr_small"


def load(path):
    rows = pq.read_table(path).to_pylist()
    mapped = {r["id"]: r for r in rows}
    assert len(mapped) == len(rows)
    return mapped


def encode(scope, model, fields):
    base = ROOT / scope
    rows = load(base / "images.parquet")
    enc = Encoder(model)
    for field in fields:
        if field == "image":
            assert model == "mistral"
            for key, row in rows.items():
                with Path(row["image_path"]).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                        raise ValueError(f"Changed bytes of {key}")
            values = [r["image_path"] for r in rows.values()]
            valid = np.arange(len(values))
            features = enc.encode_images(values)
        else:
            source = load(
                base / ("ocr.parquet" if field == "ocr" else PROFILE + ".parquet")
            )
            texts = [normalize(doc(source[key], field)) for key in rows]
            valid = np.flatnonzero([bool(s) for s in texts])
            features = enc.encode([texts[i] for i in valid], query=False)
        dest = base / f"{model}_{field}.npz"
        mat = np.zeros((len(rows), features.shape[1]), np.float32)
        mat[valid] = features
        if not np.allclose(np.linalg.norm(features, axis=1), 1, atol=2e-5):
            raise ValueError("Malformed embeddings")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, ids=list(rows), X=mat)
        tmp.replace(dest)
        print(dest, mat.shape, len(valid), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope")
    p.add_argument("model", choices=["mistral", "nf4", "bge"])
    p.add_argument(
        "fields", nargs="+", choices=["image", "ocr", "desc", "meaning", "caption"]
    )
    a = p.parse_args()
    encode(a.scope, a.model, a.fields)
