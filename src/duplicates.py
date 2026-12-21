"""Find re-encoded and cropped copies, keeping the source index and its IDs intact."""

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz import fuzz

from src.normalize import normalize

ROOT = Path("data/full")
UNIQUE = ROOT / "unique.parquet"
VECTORS = Path("artifacts/embeddings/mistral/full")


def signature(value):
    return re.sub(r"[\W_]", "", normalize(value))


def candidates(rows, vectors):
    """Use the original pixel hash, text and image embeddings for recall only."""
    hashes = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    texts = [signature(r["ocr_raw"]) for r in rows]
    pairs = set()
    for start in range(0, len(rows), 384):
        block = slice(start, start + 384)
        distance = np.bitwise_count(hashes[block, None] ^ hashes[None, start:])
        cosine = vectors[block] @ vectors[start:].T
        a, b = np.triu((distance <= 10) | (cosine >= 0.67), k=1).nonzero()
        for x, y in zip(a, b):
            i, j = int(x + start), int(y + start)
            left, right = texts[i], texts[j]
            if (
                cosine[x, y] >= 0.87
                or distance[x, y] <= 6
                or (cosine[x, y] >= 0.79 and min(len(left), len(right)) < 6)
                or (left and right and fuzz.ratio(left, right, score_cutoff=64))
            ):
                pairs.add((i, j))
    # Long matching captions may survive substantial borders or crops.
    exact = {}
    for i, t in enumerate(texts):
        if len(t) >= 12:
            exact.setdefault(t, []).append(i)
    for indices in exact.values():
        pairs.update(combinations(indices, 2))
    return sorted(pairs)


def load():
    rows = pq.read_table(
        ROOT / "indexed.parquet",
        columns=[
            "id",
            "sha256",
            "phash",
            "image_path",
            "ocr_raw",
            "ocr_confidence",
            "ocr_blocks",
            "source_url",
            "language",
        ],
    ).to_pylist()
    keys = json.loads((VECTORS / "ids.json").read_text())
    matrix = np.load(VECTORS / "vectors.npy", mmap_mode="r")
    index = {k: i for i, k in enumerate(keys)}
    if (
        len(index) != len(keys)
        or len(keys) != len(matrix)
        or len(rows) != len(keys)
        or {r["id"] for r in rows} != index.keys()
    ):
        raise ValueError("Mismatched visual index")
    return rows, matrix[[index[r["id"]] for r in rows]]


def features(row):
    import cv2 as cv
    from PIL import Image

    with open(row["image_path"], "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("Image changed since indexing")
        stream.seek(0)
        image = Image.open(stream)
        width, height = image.size
        image.thumbnail((448, 448), Image.Resampling.BILINEAR)
        frame = np.array(image.convert("RGB"))
    gray = cv.cvtColor(frame, cv.COLOR_RGB2GRAY)
    points, desc = cv.SIFT_create(nfeatures=400).detectAndCompute(gray, None)
    return width * height, frame, np.float32([p.pt for p in points]), desc


def align(a, b):
    """Fit a scale/translation using corresponding keypoints distributed across the frame."""
    import cv2 as cv

    _, x, p, left = a
    _, y, q, right = b
    if min(len(p), len(q)) < 10:
        return None
    matches = cv.BFMatcher().knnMatch(left, right, k=2)
    good = [
        (m.queryIdx, m.trainIdx) for m, n in matches if m.distance < 0.76 * n.distance
    ]
    if len(good) < 10:
        return None
    i, j = np.array(good).T
    transform, mask = cv.estimateAffinePartial2D(p[i], q[j], ransacReprojThreshold=3)
    # Some reposts were stretched independently in width and height.
    affine, inliers = cv.estimateAffine2D(p[i], q[j], ransacReprojThreshold=3)
    if (
        affine is not None
        and inliers.sum() > max(16, 1.15 * mask.sum() if mask is not None else 0)
        and affine[0, 0] > 0
        and 0.75 * affine[0, 0] < affine[1, 1] < 1.33 * affine[0, 0]
        and abs(affine[1, 0]) < 0.08 * affine[1, 1]
    ):
        transform, mask = affine, inliers
    if transform is None or mask.sum() < 10:
        return None
    support = q[j[mask.ravel() > 0]]
    span = np.ptp(support, axis=0) / y.shape[1::-1]
    if min(span) < 0.18 or abs(transform[0, 1]) > 0.08 * transform[0, 0]:
        return None
    h, w = y.shape[:2]
    aligned = cv.warpAffine(x, transform, (w, h))
    area = cv.warpAffine(np.ones(x.shape[:2], np.uint8), transform, (w, h))
    overlap = area.sum() / max(
        h * w, x.shape[0] * x.shape[1] * np.linalg.det(transform[:, :2])
    )
    if overlap < 0.5:
        return None
    valid = cv.erode(area, np.ones((5, 5), np.uint8), borderValue=0)
    delta = cv.absdiff(
        cv.GaussianBlur(aligned, (5, 5), 1), cv.GaussianBlur(y, (5, 5), 1)
    )
    diff = cv.cvtColor(delta, cv.COLOR_RGB2GRAY)
    diff[valid == 0] = 0
    values = diff[valid > 0]
    if not values.size:
        return None
    local = cv.blur(diff, (20, 20))
    return (
        int(mask.sum()),
        float(overlap),
        float(values.mean()),
        float(np.mean(values > 55)),
        int(local.max()),
    )


class Pair(NamedTuple):
    i: int
    j: int
    cosine: float
    distance: int
    pixels_a: int
    pixels_b: int
    mean: float
    peak: int
    matches: int
    coverage: float
    error: float
    outliers: float
    local_peak: int


def measure(rows, vectors, pairs):
    import cv2 as cv

    cv.setNumThreads(1)
    needed = sorted({i for pair in pairs for i in pair})
    with ThreadPoolExecutor(6) as pool:
        images = dict(zip(needed, pool.map(lambda i: features(rows[i]), needed)))

        def compare(pair):
            i, j = pair
            a, b = images[i], images[j]
            sim = float(vectors[i] @ vectors[j])
            ph = (int(rows[i]["phash"], 16) ^ int(rows[j]["phash"], 16)).bit_count()
            raw = cv.absdiff(
                cv.resize(a[1], (128, 128), interpolation=cv.INTER_AREA),
                cv.resize(b[1], (128, 128), interpolation=cv.INTER_AREA),
            )
            return Pair(
                i,
                j,
                sim,
                ph,
                a[0],
                b[0],
                float(raw.mean()),
                int(cv.blur(raw, (8, 8)).max()),
                *(align(a, b) or (0, 0, 255, 1, 255)),
            )

        return list(pool.map(compare, pairs))


def same(pair, text_a, text_b):
    """Only collapse visually corroborated copies. A similar template isn't enough."""
    short, long = sorted((text_a, text_b), key=len)
    ratio = fuzz.ratio(short, long)
    # A different number can change an otherwise identical punchline.
    numbers = [re.findall(r"\d+", s) for s in (short, long)]
    if numbers[0] and numbers[1] and numbers[0] != numbers[1]:
        return False
    if len(short) >= 5 and ratio < 85 and fuzz.partial_ratio(short, long) < 92:
        return False
    if pair.distance <= 6 and pair.mean <= 4 and pair.peak <= 22:
        return True
    if (
        len(short) >= 20
        and short == long
        and pair.cosine >= 0.92
        and (pair.distance <= 8 or (pair.matches >= 55 and pair.coverage >= 0.55))
    ):
        return True
    if pair.matches < 16 or pair.coverage < 0.62:
        return False
    if pair.error <= 5 and pair.local_peak <= 28 and pair.coverage >= 0.83:
        return True
    if len(short) < 6:
        return (
            short == long
            and pair.coverage >= 0.8
            and pair.error <= 8
            and pair.local_peak <= 42
            and pair.outliers <= 0.004
        )
    # A recognizer sometimes includes the signature of a channel in just one copy.
    if ratio < 90:
        return (
            pair.matches >= 55
            and pair.error <= 8
            and pair.outliers <= 0.005
            and pair.local_peak <= 45
            and fuzz.partial_ratio(short, long) >= 65
        )
    return (
        pair.error <= 13
        and pair.outliers <= 0.036
        and (
            pair.local_peak <= 65
            or (ratio >= 95 and len(short) >= 12 and pair.matches >= 50)
        )
    )


def group_copies(rows, pairs, texts, marked):
    """Select a representative that directly matches each of its copies."""
    neighbors = defaultdict(set)
    size = {}
    for pair in pairs:
        i, j = pair.i, pair.j
        if same(pair, texts[i], texts[j]):
            neighbors[i].add(j)
            neighbors[j].add(i)
            size[i], size[j] = pair.pixels_a, pair.pixels_b

    def priority(i):
        # Prefer an existing copy without a detected credit when the pixel
        # counts are within a factor of two. Do not edit the source artwork.
        return (
            -len(neighbors[i]),
            -size[i] * (1 if i in marked else 2),
            -(rows[i]["ocr_confidence"] or 0),
            rows[i]["id"],
        )

    groups = {}
    for i in sorted(neighbors, key=priority):
        if i not in groups:
            groups[i] = i
            for j in neighbors[i]:
                groups.setdefault(j, i)
    return {i: groups.get(i, i) for i in range(len(rows))}


def catalogue(rows, pairs):
    from src.watermarks import clean_caption, repeated_marks

    marks = repeated_marks(rows)
    cleaned = [clean_caption(r, marks) for r in rows]
    marked = {i for i, row in enumerate(rows) if cleaned[i] != (row["ocr_raw"] or "")}
    groups = group_copies(rows, pairs, [signature(s) for s in cleaned], marked)
    copies = defaultdict(list)
    for i, representative in groups.items():
        if i != representative:
            copies[representative].append({k: rows[i][k] for k in ("id", "sha256")})
    entries = []
    for i, row in enumerate(rows):
        if groups[i] != i:
            continue
        entry = {
            k: row[k]
            for k in ("id", "sha256", "phash", "image_path", "source_url", "language")
        }
        entry.update(copies=copies[i], ocr_clean=cleaned[i])
        entries.append(entry)
    stats = {
        "source": len(rows),
        "unique": len(entries),
        "copies": len(rows) - len(entries),
        "groups": sum(bool(r["copies"]) for r in entries),
        "cleaned_captions": len(marked),
    }
    return pa.Table.from_pylist(entries), stats


def validate(table, source):
    """Reject partial, duplicated or stale assignments before changing any catalogue."""
    expected = {r["id"]: r["sha256"] for r in source}
    if (
        not expected
        or len(expected) != len(source)
        or len(set(expected.values())) != len(source)
    ):
        raise ValueError("Invalid source catalogue")
    aliases, groups, texts = {}, {}, {}
    for r in table.select(["id", "sha256", "copies", "ocr_clean"]).to_pylist():
        texts[r["id"]] = r["ocr_clean"]
        for item in [r, *r["copies"]]:
            if item["id"] not in expected or expected.pop(item["id"]) != item["sha256"]:
                raise ValueError("Duplicate or unknown member of a copy group")
            groups[item["sha256"]] = r["sha256"]
            if item is not r:
                aliases[item["id"]] = r["id"]
    if expected:
        raise ValueError("Incomplete deduplication")
    return aliases, groups, texts


def build(path):
    rows, vectors = load()
    pairs = candidates(rows, vectors)
    print("Comparing", len(pairs), "pairs", flush=True)
    table, stats = catalogue(rows, measure(rows, vectors, pairs))
    validate(table, rows)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    validate(pq.read_table(tmp), rows)
    tmp.replace(path)
    print(stats, flush=True)
    return stats


if __name__ == "__main__":
    build(Path("results/quality_team/unique.pending.parquet"))
