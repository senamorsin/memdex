"""Find visible source credits in the screened search catalogue. Run offline."""

import os
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from experiments.quality.context import put, read
from src import clearance, duplicates, watermarks
from src import watermark_filter as output
from src.facets import PATH, Catalogue
from src.normalize import normalize

REVIEWED = Path("data/private/watermarks/reviewed.json")

# Include frequent OCR truncations of the small source labels.
BRAND = re.compile(
    r"(?:madeat)?i?mgflip(?:c[oо][mn]?)?|ifunny(?:[cс][oеe]?|mobi)?|"
    r"(?:www)?boredpanda(?:co[mnr]?)?|idaprikol(?:r[uit]?)?|(?:madewith)?mematic|"
    r"demotivatorium(?:ru)?|memearsenal(?:r[ue])?|memegenerator(?:ne[tl])?|"
    r"(?:via)?9gag(?:com(?:gag\d+)?)?|risovach(?:ru?)?|admemru|yaplakalcom"
)
CHANNEL = re.compile(
    r"(?:(?:тг|tg|телеграм(?:м)?|telegram)(?:[ -]?канал)?\s*[:|/@—-]\s*@?"
    r"|(?:тг|tg)\s+@?|(?:https?://)?(?:[tт]\.me|vk\.com|вк\.ком)/)"
    r"[\w.][\w. -]{2,36}"
)
CHANNEL_LABEL = re.compile(r"(?:тг|tg|телеграм(?:м)?|telegram)(?:[ -]?канал)?\s*:")


def geometry(block, size):
    w, h = size
    x, y = zip(*block["polygon"], strict=True)
    left, right = min(x) / w, max(x) / w
    top, bottom = min(y) / h, max(y) / h
    width, height = right - left, bottom - top
    if width > 0 and height > 0:
        return (left + right) / 2, (top + bottom) / 2, width, height
    return None


def credit(row, repeated, size):
    """Match compact standalone credits. Avoid headers of posts and dialogue."""
    for block, (text, key, address, small) in zip(
        row.get("ocr_blocks") or (), watermarks._parts(row), strict=True
    ):
        if len(block.get("polygon") or ()) < 3:
            continue
        coords = geometry(block, size)
        if not coords:
            continue
        x, y, width, height = coords
        edge = x < 0.16 or x > 0.84 or y < 0.10 or y > 0.90
        vertical = width < 0.06 and height < 0.45 and height > width * 2
        compact = (width <= 0.48 and height <= 0.065) or vertical
        if BRAND.fullmatch(key) and (
            (compact and (edge or small or vertical))
            or (edge and height <= 0.09 and width <= 0.68)
        ):
            return "brand"
        if (
            key in {"tiktok", "tiktoklite", "tiktokцite", "tiktokцto"}
            and compact
            and (x < 0.18 or x > 0.82 or y < 0.1 or y > 0.9)
        ):
            return "brand"
        # Likee places the small heart and wordmark halfway down the left
        # edge. OCR can merge the heart into the word as one or two symbols.
        if (
            re.fullmatch(r"[еe01]{0,2}likee", key)
            and 0.06 <= x <= 0.20
            and 0.38 <= y <= 0.60
            and width <= 0.23
            and height <= 0.08
        ):
            return "brand"
        norm = normalize(text)
        if (CHANNEL.fullmatch(norm) or CHANNEL_LABEL.fullmatch(norm)) and (
            (compact and (small or edge or height <= 0.04))
            or (":" in norm and height <= 0.085 and width <= 0.55)
        ):
            return "channel"
        if not compact:
            continue
        if address:
            if norm.startswith("@"):
                # Give a standalone name at the top left the benefit of the doubt.
                if (y >= 0.25 or x >= 0.55) and (
                    small or y >= 0.9 or (edge and height <= 0.035)
                ):
                    return "handle"
            elif edge or vertical or (small and y >= 0.8):
                return "domain"
        # A recurring word in the middle of prose or the byline of a post is
        # weak evidence. Allow the small central credits over the image itself.
        if (
            small
            and key in repeated
            and (x >= 0.45 or y >= 0.25)
            and (edge or (0.4 <= y <= 0.6 and len(key) >= 9))
        ):
            return "recurring"
    return None


def public_rows():
    """Repeat the production eligibility checks before inspecting any pixels."""
    source = duplicates.ROOT / "indexed.parquet"
    table = pq.read_table(duplicates.UNIQUE)
    rows = pq.read_table(source, columns=["id", "sha256", "image_path"]).to_pylist()
    aliases, _, _ = duplicates.validate(table, rows)
    allowed = clearance.screened(clearance.overlay("full"), source)
    for k, hold in zip(
        table["id"].to_pylist(), table["reported"].to_pylist(), strict=True
    ):
        if hold is not False:
            allowed.pop(k, None)
    catalogue = Catalogue(
        PATH, [r["id"] for r in rows], cleared=allowed, aliases=aliases
    )
    visible = [r for r in rows if r["id"] in catalogue.items]
    blocks = pq.read_table(source, columns=["id", "ocr_blocks"])
    lookup = {r["id"]: r["ocr_blocks"] for r in blocks.to_pylist()}
    for row in visible:
        row["ocr_blocks"] = lookup[row["id"]]
    return visible


def scan(rows, reviewed):
    public = {r["id"]: r["sha256"] for r in rows}
    seen = {r["sha256"] for r in reviewed}
    if not seen <= set(public.values()) or len(seen) != len(reviewed):
        raise ValueError("Check the reviewed watermark references")
    marked = {sha: "reviewed" for sha in seen}
    refs = [r for r in reviewed if "box" in r]
    if refs:
        from experiments.quality.mark_templates import detect

        for sha in detect(rows, refs):
            marked.setdefault(sha, "template")
    repeated = watermarks.repeated_marks(rows)
    for row in rows:
        sha = row["sha256"]
        if sha in marked or not row["ocr_blocks"]:
            continue
        with Image.open(row["image_path"]) as image:
            size = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                size = size[::-1]
        reason = credit(row, repeated, size)
        if reason:
            marked[sha] = reason
    result = {"version": 1, "snapshot": output.snapshot(public), "marked": marked}
    output.exclusions(result, public)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    rows = public_rows()
    result = scan(rows, read(REVIEWED) if REVIEWED.exists() else [])
    put(output.PATH, result)
    print("Scanned", len(rows), "Excluded", len(result["marked"]))
    print(dict(Counter(result["marked"].values())))
