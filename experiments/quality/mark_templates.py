"""Offline search for reviewed watermarks in a previously screened catalogue."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

WIDTH = 352
SCALES = (1.0, 0.96, 1.04, 0.90, 1.10)


def _edges(row):
    content = Path(row["image_path"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != row["sha256"]:
        raise ValueError("Changed catalogue image")
    gray = cv.imdecode(np.frombuffer(content, np.uint8), cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Unreadable catalogue image")
    height, width = gray.shape
    ratio = min(WIDTH / width, 2 * WIDTH / height)
    small = cv.resize(gray, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
    # Subtract a local background to distinguish lettering from the underlying
    # photograph. Clip very strong edges so a single border cannot dominate.
    blur = cv.GaussianBlur(small, (9, 9), 1.7)
    return np.clip(cv.subtract(small, blur, dtype=cv.CV_32F), -32, 32)


def _anchor(row, box):
    edge = _edges(row)
    h, w = edge.shape
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("Invalid reference box")
    patch = edge[round(h * y0) : round(h * y1), round(w * x0) : round(w * x1)]
    if min(patch.shape) < 6 or patch.size < 240 or patch.std() < 2:
        raise ValueError("Insufficient reference detail")
    variants = [
        cv.resize(patch, None, fx=s, fy=s, interpolation=cv.INTER_LINEAR)
        for s in SCALES
    ]
    return box, variants


def _match(edge, anchor):
    (x0, y0, x1, y1), templates = anchor
    h, w = edge.shape
    # Position is informative. Keep matching local to the reviewed logo.
    left = max(0, round(w * (x0 - 0.13)))
    top = max(0, round(h * (y0 - 0.13)))
    roi = edge[top : round(h * (y1 + 0.13)), left : round(w * (x1 + 0.13))]
    best = None
    for template in templates:
        th, tw = template.shape
        if th > roi.shape[0] or tw > roi.shape[1]:
            continue
        response = cv.matchTemplate(roi, template, cv.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv.minMaxLoc(response)
        if score < 0.68 or (best and score <= best["score"]):
            continue
        sample = roi[y : y + th, x : x + tw]
        # Require independent agreement on each half along the longer axis.
        axis = int(tw >= th)
        parts = np.array_split(template, 2, axis)
        windows = np.array_split(sample, 2, axis)
        minimum = min(
            float(cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0])
            for a, b in zip(windows, parts, strict=True)
        )
        if minimum >= 0.52 and sample.std() >= 2:
            x += left
            y += top
            best = {
                "score": score,
                "minimum": minimum,
                "box": [x / w, y / h, (x + tw) / w, (y + th) / h],
            }
    return best


def detect(rows, references, workers=4):
    """Return strong matches keyed by SHA-256, with zero-based reference numbers.

    Both inputs must come from the already screened catalogue. Boxes use
    normalized left, top, right, bottom coordinates. Images stay on disk.
    """
    if workers not in range(1, 5):
        raise ValueError("Expected one to four CPU workers")
    if not references:
        return {}
    lookup = {row["sha256"]: row for row in rows}
    if len(lookup) != len(rows) or any(r["sha256"] not in lookup for r in references):
        raise ValueError("Expected unique records and visible references")
    previous = cv.getNumThreads()
    try:
        cv.setNumThreads(1)
        anchors = [_anchor(lookup[r["sha256"]], r["box"]) for r in references]

        def find(row):
            edge = _edges(row)
            best = None
            for i, anchor in enumerate(anchors):
                match = _match(edge, anchor)
                if match and (not best or match["score"] > best["score"]):
                    best = {"reference": i, **match}
            return best

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = pool.map(find, rows)
            return {
                row["sha256"]: hit
                for row, hit in zip(rows, results, strict=True)
                if hit
            }
    finally:
        cv.setNumThreads(previous)
