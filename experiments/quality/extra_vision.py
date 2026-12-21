"""Alternative visual views, with the same processing for the pilot and old catalogue."""

import argparse
import hashlib

import numpy as np
from PIL import Image, ImageOps

from experiments.quality.context import digest
from experiments.quality.encode import ROOT, load
from src.embeddings import Encoder


def center(path):
    # Diagnostic only. Masked borders are never written back to the source file.
    with Image.open(path) as raw:
        pic = ImageOps.exif_transpose(raw).convert("RGB")
    w, h = pic.size
    return pic.crop(
        (round(0.055 * w), round(0.055 * h), round(0.945 * w), round(0.945 * h))
    )


def run(scope, view, fields):
    folder = ROOT / scope
    keys = load(folder / "images.parquet")
    ocr = load(folder / "ocr.parquet") if "joint" in fields else {}
    encoder = Encoder(view)
    for field in fields:
        name = f"{view}_{field}"
        cache = folder / "cache" / name
        cache.mkdir(parents=True, exist_ok=True)
        chunks = []
        size = 56
        for start in range(0, len(keys), size):
            ids = list(keys)[start : start + size]
            paths = [keys[k]["image_path"] for k in ids]
            texts = (
                [(ocr[k].get("ocr_raw") or "")[:360] for k in ids]
                if field == "joint"
                else []
            )
            stamp = hashlib.sha256(
                repr(
                    (digest(__file__), name, [keys[k]["sha256"] for k in ids], texts)
                ).encode()
            ).hexdigest()
            target = cache / (stamp + ".npy")
            if not target.exists():
                for path, key in zip(paths, ids, strict=True):
                    if digest(path) != keys[key]["sha256"]:
                        raise ValueError("image changed")
                if field == "crop":
                    mat = encoder.encode_images([center(path) for path in paths])
                elif field in ("image", "joint") and view == "qv":
                    mat = encoder.encode_images(
                        paths, texts=texts or None, max_pixels=448**2
                    )
                else:
                    mat = encoder.encode_images(paths)
                tmp = target.with_suffix(".tmp.npy")
                np.save(tmp, mat)
                tmp.replace(target)
            chunks.append(np.load(target))
            if start % (size * 6) == 0:
                print(name, start + len(ids), len(keys), flush=True)
        matrix = np.concatenate(chunks)
        assert np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=2e-5)
        dest = folder / (name + ".npz")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, ids=list(keys), X=matrix)
        tmp.replace(dest)
        print(dest, matrix.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope")
    p.add_argument("encoder", choices=["qv", "mistral"])
    p.add_argument("fields", nargs="+", choices=["image", "joint", "crop"])
    a = p.parse_args()
    run(a.scope, a.encoder, a.fields)
