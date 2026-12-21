"""Checked originals and lightweight, uncropped previews for public cards."""

import hashlib
import io
import mimetypes
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps

from src import final_catalogue

WIDTHS = (384, 640)
THUMBNAILS = OrderedDict()
LOCK = threading.Lock()
# Limit decoded images and simultaneous resizes during grid bursts.
RESIZES = threading.BoundedSemaphore(4)


def _source(engine, key):
    if key not in engine.catalogue.items:
        raise ValueError("Not a public card")
    path = engine.records[key].get("image_path")
    if not path:
        raise ValueError("Unknown image path")
    release = getattr(engine, "final", None)
    if release is not None and key in release.hashes:
        return Path(path), release.hashes[key], True
    cleared = getattr(engine, "cleared", None)
    if cleared is not None and not cleared.get(key):
        raise ValueError("Missing clearance")
    return Path(path), cleared[key] if cleared is not None else None, False


def _read(path, expected, external):
    if external:
        return final_catalogue.image_bytes(path, expected)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Image changed since approval")
    return data, mimetypes.guess_type(str(path))[0] or "application/octet-stream"


@lru_cache(maxsize=65536)
def _dimensions(path, expected, external):
    # Read only requested cards to avoid a full archive scan at startup.
    data, _ = _read(path, expected, external)
    with Image.open(io.BytesIO(data)) as image:
        if image.getexif().get(274) in (5, 6, 7, 8):
            return image.height, image.width
        return image.size


def metadata(engine, key):
    try:
        width, height = _dimensions(*_source(engine, key))
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
        return {}
    return {"thumbnail": "/thumbnail/" + key, "width": width, "height": height}


def _resize(data, width):
    with RESIZES, Image.open(io.BytesIO(data)) as image:
        # Keep the entire caption for portrait and landscape cards. Apply
        # orientation after downsampling to avoid a full-size rotated copy.
        box = (width, width * 3)
        if image.getexif().get(274) in (5, 6, 7, 8):
            box = box[::-1]
        image.thumbnail(box, Image.Resampling.LANCZOS)
        thumb = ImageOps.exif_transpose(image)
        encoded = io.BytesIO()
        thumb.save(encoded, format="WEBP", quality=84, method=2)
        return encoded.getvalue()


def read(engine, key, width=None):
    """Check current access and source bytes even on a thumbnail cache hit."""
    if width is not None and width not in WIDTHS:
        raise ValueError("Unknown thumbnail size")
    source = _source(engine, key)
    data, mime = _read(*source)
    if width is None:
        return data, mime
    identity = source[1] or hashlib.sha256(data).hexdigest()
    token = identity, width
    with LOCK:
        if token in THUMBNAILS:
            THUMBNAILS.move_to_end(token)
            return THUMBNAILS[token], "image/webp"
    preview = _resize(data, width)
    # Store only the encoded result and cap total memory at 64 MiB.
    if len(preview) <= 256 * 1024:
        with LOCK:
            THUMBNAILS[token] = preview
            if len(THUMBNAILS) > 256:
                THUMBNAILS.popitem(last=False)
    return preview, "image/webp"
