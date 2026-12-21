"""Per-meme descriptors without labels, identifiers or corpus statistics."""

import re
from math import log, log1p

import numpy as np
from PIL import Image, ImageOps


def _style(row):
    text = (row.get("ocr_clean") or row.get("ocr_raw") or "").strip()
    words = re.findall(r"\w+", text.casefold())
    chars = max(len(text), 1)
    count = max(len(words), 1)
    confidence = row.get("ocr_confidence") or 0
    return [
        log1p(len(text)),
        log1p(len(words)),
        sum(map(len, words)) / count,
        len(set(words)) / count,
        sum(map(str.isupper, text)) / chars,
        sum(map(str.isdigit, text)) / chars,
        sum(c in ".,;:!?…–—-" for c in text) / chars,
        "?" in text,
        "!" in text,
        ":" in text,
        bool(re.search(r"(.)\1{2,}", text)),
        text.casefold().startswith("когда "),
        confidence if np.isfinite(confidence) else 0,
    ]


def _layout(row):
    with Image.open(row["image_path"]) as raw:
        # OCR coordinates refer to the displayed original, including EXIF rotation.
        image = ImageOps.exif_transpose(raw)
        w, h = image.size
        thumb = image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    gray = np.asarray(thumb.convert("L"), dtype=np.float32) / 255
    rgb = np.asarray(thumb, dtype=np.float32) / 255
    out = [
        log(w * h),
        log(w / h),
        np.ptp(rgb, axis=2).mean(),
        (gray > 0.94).mean(),
        (gray < 0.06).mean(),
    ]
    # Separate header, body and footer to capture captions and panel structure.
    for band in np.split(gray, 3):
        out.extend([band.mean(), band.std(), np.abs(np.diff(band, axis=1)).mean()])

    boxes = []
    for block in row.get("ocr_blocks") or ():
        points = np.asarray(block.get("polygon") or ())
        if len(points) < 3 or not np.isfinite(points).all():
            continue
        points = np.clip(points / [w, h], 0, 1)
        x, y = points.min(axis=0)
        width, height = np.ptp(points, axis=0)
        boxes.append([width * height, height, x + width / 2, y + height / 2])
    area, height, cx, cy = np.asarray(boxes or [[0] * 4]).T
    return [
        *out,
        log1p(len(boxes)),
        area.sum(),
        height.mean(),
        cx.std(),
        cy.mean(),
        cy.std(),
    ]


def features(rows):
    """Return unscaled dense arrays in row order. Fit scaling inside each fold."""
    return {
        name: np.asarray([extract(row) for row in rows], dtype=np.float32).reshape(
            len(rows), size
        )
        for name, extract, size in (("style", _style, 13), ("layout", _layout, 20))
    }
