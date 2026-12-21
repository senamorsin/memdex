"""Suppress source credits for text comparisons only. Never edit stored OCR."""

import math
import re
from collections import defaultdict
from statistics import median

from src.normalize import normalize

# Whole blocks only. A website or handle mentioned in a sentence may be the joke.
_ADDRESS = re.compile(
    r"(?:@\s*[\w.]{3,}|(?:https?://|www\.)\S+|"
    r"(?:[\w-]+\.)+(?:ru|com|net|org|io|me|su|рф|cc|co|tv|xyz)(?:/\S*)?)"
)


def _height(block):
    points = block.get("polygon") or ()
    if len(points) < 3:
        return 0
    ys = [point[1] for point in points]
    h = max(ys) - min(ys)
    return h if math.isfinite(h) else 0


def _parts(row):
    blocks = row.get("ocr_blocks") or ()
    heights = [_height(b) for b in blocks]
    texts = [b["text"] for b in blocks]
    # No image dimensions are needed. Compare each line with the other lines,
    # excluding itself so even a two-line image has a meaningful reference.
    for i, text in enumerate(texts):
        norm = normalize(text)
        key = re.sub(r"[\W_]", "", norm)
        address = bool(_ADDRESS.fullmatch(norm))
        small = False
        if heights[i] and (address or 7 <= len(key) <= 48):
            others = [h for j, h in enumerate(heights) if h and j != i]
            small = bool(others) and heights[i] <= 0.75 * median(others)
        yield text, key, address, small


def repeated_marks(rows):
    """Learn short, consistently small credits across distinct surrounding texts."""
    counts = defaultdict(set)
    small_contexts = defaultdict(set)
    for row in rows:
        parts = list(_parts(row))
        if len(parts) < 2:
            continue
        for _, key, _, small in parts:
            if not (7 <= len(key) <= 48) or key.isdecimal():
                continue
            context = "".join(k for _, k, _, _ in parts if k != key)
            if len(context) < 5:
                continue
            counts[key].add(context)
            if small:
                small_contexts[key].add(context)
    # A copied image or repeated printing on one image is only one observation.
    return frozenset(
        key
        for key, contexts in small_contexts.items()
        if len(contexts) >= 6 and len(contexts) >= 0.75 * len(counts[key])
    )


def clean_caption(row, repeated):
    """Return caption text without small addresses or recurring source blocks."""
    raw = row.get("ocr_raw") or ""
    parts = list(_parts(row))
    if len(parts) < 2:
        return raw
    keep = [
        text
        for text, key, address, small in parts
        if not (small and (address or key in repeated))
    ]
    if len(keep) == len(parts) or not keep:
        return raw
    # Do not silently lose unrelated words if raw text and blocks are misaligned.
    if raw.split() != " ".join(p[0] for p in parts).split():
        return raw
    return " ".join(keep)
