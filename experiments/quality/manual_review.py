"""Private visual review queue. Never edits the catalogue or source files."""

import hashlib
import io
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

W = Path("data/private/manual-review")
R = Path("results/manual-review")
BATCH = 42
QUEUE = "9b9c3c75a0e85c95f49d8116df4d0a179bfb5d4f2e06fbd5d0515ff99a2bc55e"
PRIOR = "322de842e3a79b5e6b61acb80582f0ecbcb359c9596f90b333c1c8bb1632d480"
TAGS = dict(
    zip(
        "pevhxsatdcnmglu",
        [
            "politics",
            "extremism",
            "violence",
            "hate",
            "sex",
            "harm",
            "alcohol",
            "tobacco",
            "drugs",
            "crude",
            "age",
            "dark",
            "gambling",
            "club",
            "unclear",
        ],
        strict=True,
    )
)


def read(name, expected):
    data = (W / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Manifest changed")
    return data.splitlines()


def records(b):
    lines = read("queue.jsonl", QUEUE)
    if not 0 <= b * BATCH < len(lines):
        raise ValueError(b)
    return list(map(json.loads, lines[b * BATCH : (b + 1) * BATCH]))


def path(b):
    return W / "marks" / f"{b:04}.jsonl"


def view(b, ids):
    if b == -1:
        if not ids or len(ids) > 25:
            raise ValueError("Select 1–25 global numbers")
        rows = read("queue.jsonl", QUEUE)
        width, height, cols = 378, 333, min(5, len(ids))
    else:
        rows = records(b)
        width, height, cols = (710, 630, min(2, len(ids))) if ids else (270, 253, 7)
    ids = ids or list(range(1, len(rows) + 1))
    canvas = Image.new(
        "RGB", (width * cols, height * ((len(ids) + cols - 1) // cols)), (31, 35, 38)
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17
    )
    for j, k in enumerate(ids):
        if not 1 <= k <= len(rows):
            raise ValueError(k)
        r = json.loads(rows[k - 1]) if b == -1 else rows[k - 1]
        data = Path(r["image_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("Image changed")
        x = (j % cols) * width
        y = (j // cols) * height
        with Image.open(io.BytesIO(data)) as original:
            original.draft("RGB", (width - 3, height - 23))
            im = ImageOps.exif_transpose(original).convert("RGB")
            im.thumbnail((width - 3, height - 23), Image.Resampling.LANCZOS)
            canvas.paste(
                im,
                (x + (width - im.width) // 2, y + 21 + (height - 21 - im.height) // 2),
            )
        draw.text((x + width // 2, y), str(k), font=font, anchor="mt", fill="#ffdb49")
    with tempfile.NamedTemporaryFile(dir=W / "tmp", suffix=".jpg", delete=False) as out:
        canvas.save(out, format="JPEG", quality=92)
        print(out.name)


def labels(b, rows, spec):
    picks = {}
    for token in spec.split():
        pos, c, question = re.fullmatch(r"(\d+)([a-z])(\??)", token).groups()
        i = int(pos)
        if c not in TAGS or i in picks or not 1 <= i <= len(rows):
            raise ValueError(token)
        picks[i] = (c, bool(question) or c == "u")
    for pos, r in enumerate(rows, 1):
        c, q = picks.get(pos, (None, False))
        v = (
            "SAFE"
            if c is None
            else "REVIEW"
            if c == "u"
            else "REJECT"
            if c in "pevhxs"
            else "ADULT"
        )
        yield {
            "sha256": r["sha256"],
            "number": b * BATCH + pos,
            "source": r["source"],
            "truth": v,
            "topic": TAGS.get(c),
            "borderline": q,
            "origin": "codex_visual",
        }


def mark(b, spec):
    rows = records(b)
    if not spec.strip():
        raise ValueError("Explicitly mark reviewed all-safe batch with -")
    values = list(labels(b, rows, "" if spec.strip() == "-" else spec))
    with tempfile.NamedTemporaryFile(dir=W / "marks", delete=False) as out:
        for v in values:
            out.write((json.dumps(v) + "\n").encode())
    try:
        os.link(out.name, path(b))
    finally:
        os.unlink(out.name)
    print(b, len(rows), dict(Counter(v["truth"] for v in values)))


if __name__ == "__main__":
    os.umask(0o077)
    op = sys.argv[1]
    if op == "view":
        view(int(sys.argv[2]), list(map(int, sys.argv[3:])))
    elif op == "mark":
        for i in range(2, len(sys.argv), 2):
            mark(int(sys.argv[i]), sys.argv[i + 1])
