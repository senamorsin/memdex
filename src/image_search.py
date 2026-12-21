"""Perceptual search over approved originals. Build with python -m src.image_search full."""

import argparse
import hashlib
import io
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageOps

from src import previews

logger = logging.getLogger(__name__)
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 8_000_000
DECODE_SLOTS = threading.BoundedSemaphore(4)
ROOT = Path("artifacts/indexes")
DIM = 256
VERSION = 2
IN_MEMORY_LIMIT = 512


def _describe(data, *, upload):
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
        if upload and (
            image.width * image.height > MAX_PIXELS
            or max(image.size) > 8192
            or getattr(image, "is_animated", False)
        ):
            raise ValueError("Expected a small still image")
        # Let libjpeg skip full-resolution decoding. Rotate the small copy only.
        size = image.size
        image.draft("RGB", (48, 48))
        image.thumbnail((96, 96), Image.Resampling.BILINEAR)
        if image.getexif().get(274) in (5, 6, 7, 8):
            size = size[::-1]
        frame = ImageOps.exif_transpose(image)
        if frame.has_transparency_data:
            white = Image.new("RGB", frame.size, "white")
            rgba = frame.convert("RGBA")
            white.paste(rgba, mask=rgba.getchannel("A"))
            frame = white
        rgb = frame.convert("RGB").resize((12, 12), Image.Resampling.BILINEAR)
    # Shape across the whole frame and in the central area, where overlaid
    # captions have less influence. A contrast floor suppresses JPEG noise.
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)

    def shape(pixels):
        centered = pixels.ravel() - pixels.mean()
        return centered / max(np.linalg.norm(centered), 12 * pixels.shape[0])

    # Coarse absolute colour helps distinguish flat or low-contrast pictures.
    colors = np.asarray(rgb.resize((4, 4), Image.Resampling.BOX), dtype=np.float32)
    features = np.concatenate(
        (shape(gray), 0.8 * shape(gray[2:-2, 2:-2]), (colors.ravel() - 128) / 800)
    )
    return features, size


def _query(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Invalid image size")
    try:
        with DECODE_SLOTS:
            return _describe(data, upload=True)[0]
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image upload") from exc


def _matrix(engine, ids):
    def row(key):
        data, _ = previews.read(engine, key)
        return _describe(data, upload=False)

    with ThreadPoolExecutor(max_workers=4) as pool:
        features, sizes = zip(*pool.map(row, ids))
    return np.stack(features), np.array(sizes, dtype=np.int32)


def _identity(engine, ids):
    # Reordering, withdrawal or replacement invalidates the entire cache.
    rows = [(k, engine.cleared[k]) for k in ids]
    return hashlib.sha256(json.dumps([VERSION, rows]).encode()).hexdigest()


def build(engine, scope):
    ids = list(engine.catalogue.items)
    signature = _identity(engine, ids)
    matrix, sizes = _matrix(engine, ids)
    target = ROOT / scope / "image_search.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as tmp:
        np.savez(tmp, signature=signature, features=matrix, sizes=sizes)
        tmp.close()
        Path(tmp.name).replace(target)
    return target


class ImageIndex:
    def __init__(self, public, ids, matrix, sizes):
        self.public = public
        self.ids = ids
        self.positions = {key: i for i, key in enumerate(ids)}
        self.sizes = dict(zip(ids, map(tuple, sizes.tolist()), strict=True))
        self.matrix = matrix
        self.offset = 0.5 * np.einsum("ij,ij->i", matrix, matrix)

    @classmethod
    def load(cls, engine, scope):
        public = engine.catalogue.items
        ids = list(public)
        if not ids:
            return None
        path = ROOT / scope / "image_search.npz"
        try:
            if len(ids) <= IN_MEMORY_LIMIT:
                return cls(public, ids, *_matrix(engine, ids))
            if not path.exists() or engine.cleared is None:
                return None
            with np.load(path, allow_pickle=False) as cache:
                if cache["signature"].item() != _identity(engine, ids):
                    raise ValueError("Image catalogue changed")
                matrix, sizes = cache["features"], cache["sizes"]
            if (
                matrix.shape != (len(ids), DIM)
                or matrix.dtype != np.float32
                or not np.isfinite(matrix).all()
                or sizes.shape != (len(ids), 2)
                or sizes.dtype != np.int32
                or np.any(sizes <= 0)
            ):
                raise ValueError("Unexpected image features")
        except (
            OSError,
            ValueError,
            BadZipFile,
            KeyError,
            Image.DecompressionBombError,
        ) as exc:
            logger.warning("Rebuild image index for %s: %s", scope, exc)
            return None
        return cls(public, ids, matrix, sizes)

    def extended(self, engine):
        """Reuse the public index without changing its on-disk signature."""
        extra = list(engine.catalogue.age_items)
        try:
            matrix, sizes = _matrix(engine, extra)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            logger.warning("Cannot extend image search with age-labelled images: %s", exc)
            return self
        return ImageIndex(
            engine.catalogue.items,
            self.ids + extra,
            np.concatenate((self.matrix, matrix)),
            np.concatenate((np.asarray(list(self.sizes.values())), sizes)),
        )

    def search(self, data: bytes, k: int, allowed) -> list[str]:
        query = _query(data)
        if not allowed or k < 1:
            return []
        # Rank by squared Euclidean distance, dropping the constant query norm.
        # einsum keeps a single thread per scan, even on many-core BLAS builds.
        scores = np.einsum("ij,j->i", self.matrix, query) - self.offset
        if allowed is not self.public or len(allowed) != len(self.ids):
            rows = np.fromiter(
                (self.positions[key] for key in allowed if key in self.positions),
                dtype=np.intp,
            )
        else:
            rows = np.arange(len(self.ids))
        count = min(k, len(rows))
        if not count:
            return []
        top = rows[np.argpartition(-scores[rows], count - 1)[:count]]
        ranked = top[np.lexsort((top, -scores[top]))]
        return [self.ids[i] for i in ranked if self.ids[i] in allowed]


if __name__ == "__main__":
    from src.api import CatalogueData

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("full", "validation"))
    args = parser.parse_args()
    catalogue = CatalogueData(args.scope)
    print("Indexing", len(catalogue.catalogue.items), "approved images", flush=True)
    print(build(catalogue, args.scope))
