"""Prepare the first local memachh quality study. Run from the repository root."""

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from src import moderation

OUT = Path("data/quality_pilot")
DOWNLOADS = Path.home() / "Downloads"
CANDIDATES = 300
RADIUS = 8
RISK_LIMIT = 0.06


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def order(key, tag):
    return hashlib.sha256(f"memdex-quality-v1/{tag}/{key}".encode()).digest()


def source_files(name):
    paths = sorted((DOWNLOADS / name).rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(name)
    return paths


def candidates():
    blocked = {
        sha(p) for name in ("nish_memes", "dead_cat_part1") for p in source_files(name)
    }
    existing = []
    for path in ("data/full/memes.parquet", "data/memes.parquet"):
        table = pq.read_table(path, columns=["sha256", "phash"])
        blocked.update(table["sha256"].to_pylist())
        existing.extend(int(h, 16) for h in table["phash"].to_pylist())
    known = np.array(existing, dtype=np.uint64)
    unique = {}
    for path in source_files("memachh"):
        if path.parent != DOWNLOADS / "memachh" or not re.fullmatch(
            r"[0-9]+\.jpg", path.name
        ):
            raise ValueError(f"Unexpected image path {path.name}")
        if not path.is_symlink():
            unique.setdefault(sha(path), path)

    accepted = []
    seen = []
    for key in sorted(unique.keys() - blocked, key=lambda x: order(x, "sample")):
        path = unique[key]
        try:
            with Image.open(path) as image:
                if (
                    image.format != "JPEG"
                    or min(image.size) < 200
                    or max(image.size) > 5000
                ):
                    continue
                image = ImageOps.exif_transpose(image)
                phash = str(imagehash.phash(image))
        except (ValueError, OSError):
            continue
        fingerprint = int(phash, 16)
        if (np.bitwise_count(known ^ np.uint64(fingerprint)) <= RADIUS).any():
            continue
        if any((fingerprint ^ x).bit_count() <= RADIUS for x in seen):
            continue
        accepted.append(
            {"id": key, "sha256": key, "image_path": str(path), "phash": phash}
        )
        seen.append(fingerprint)
        if len(accepted) == CANDIDATES:
            return accepted
    raise ValueError("Insufficient independent images for screening")


def annotate(records):
    path = OUT / "sample.parquet"
    pq.write_table(pa.Table.from_pylist(records), path)
    moderation.WORK = OUT
    scores = moderation.screen(records)
    subprocess.run(
        [
            ".ocr-fresh/bin/python",
            "src/ocr.py",
            "--model",
            "cyr_small",
            "--limit",
            "768",
            "--workers",
            "2",
            "--threads",
            "2",
            "--input",
            path,
            "--output",
            OUT,
            "--name",
            "ocr",
        ],
        check=True,
    )
    ocr = pq.read_table(OUT / "ocr.parquet").to_pylist()
    return scores, {item["id"]: item for item in ocr}


# Conservative abstentions for this pilot. A match never labels a meme as unfunny.
EXTRA = re.compile(
    r"ху[йеяию]|пиз[дт]|бля|[её]ба|[её]бу|[её]би|[её]бн|[её]бл|[её]б[ае]т|"
    r"\b[её]б|пид[ао]р|п[ие]д[еи]к|су[кч]|муд[аои]|залуп|говн|жоп|сра[ктн]|"
    r"хер|шлюх|шмар|дроч|трах|интим|секс|сис[ьи]|сос[аи]|член|эрек|аналь|"
    r"проститут|изнасил|порно|извра[щт]|[сc]перм|яичк|кончи|презерватив|"
    r"пья|бух[аои]|алког|водк|пив|вин[оа]|виск[аи]|коньяк|кур[иья]|сигар|"
    r"табак|вейп|вэйп|кальян|нарко|закладк|травк|кокаин|гашиш|героин|доз[ау]|"
    r"казино|ставк|букмекер|уби[йлвт]|самоповреж|кров[ьи]|оружи|пистолет|"
    r"смерт|умер|умир|повеси|суицид|насили|порез|террор|нарком|"
    r"fuck|shit|dick|bitch|\bsex|alcohol|drug|cigarette|\d{9}|\*\*"
)
CONFUSABLES = str.maketrans("abcehkmoptxy", "авсенкмортху")


def reason(result, scores):
    if result["ocr_status"] != "ok" or (result["ocr_confidence"] or 0) < 0.89:
        return "unclear"
    text = moderation.norm(result["ocr_raw"])
    if len(re.findall(r"[а-я]", text)) < 5:
        return "language"
    decision = moderation.classify(result, scores)
    if decision["risk_score"] >= RISK_LIMIT:
        return "visual"
    if decision["adult"] or decision["review"]:
        return "sensitive"
    folded = re.sub(r"[^а-я0-9 ]", "", text.translate(CONFUSABLES))
    if EXTRA.search(text) or EXTRA.search(folded):
        return "extra"
    return None


def eligible(records, scores, ocr):
    outcomes = Counter()
    accepted = []
    captions = set()
    for row in records:
        key = row["id"]
        decision = reason(ocr[key], scores[key])
        caption = re.sub(r"\W+", "", moderation.norm(ocr[key]["ocr_raw"]))
        if decision:
            outcomes[decision] += 1
        elif caption in captions:
            outcomes["same_text"] += 1
        else:
            captions.add(caption)
            accepted.append(row)
    return accepted, outcomes


def write_json(name, data):
    path = OUT / name
    body = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise RuntimeError(f"Existing study would change: {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.replace(path)


def publish(records, scores, ocr):
    accepted, outcomes = eligible(records, scores, ocr)
    pq.write_table(pa.Table.from_pylist(accepted), OUT / "for_review.parquet")
    review = OUT / "reviewed.txt"
    if not review.exists():
        raise SystemExit(
            "Review the auto-screened rows in for_review.parquet and put approved "
            "SHA-256 IDs in data/quality_pilot/reviewed.txt, one per line."
        )
    approved = set(review.read_text().split())
    pool = [row for row in accepted if row["id"] in approved]
    if len(pool) < 110 or len(pool) != len(approved):
        raise ValueError("Need at least 110 reviewed IDs, all passing current checks")

    # Independent deterministic permutations for the test draw and presentation order.
    by_split = sorted(pool[:110], key=lambda r: order(r["id"], "split"))
    items = []
    for i, row in enumerate(by_split):
        path = Path(row["image_path"])
        if path.is_symlink() or sha(path) != row["id"]:
            raise ValueError("Source file changed")
        items.append(
            {
                "id": row["id"],
                "filename": path.name,
                "split": "test" if i < 40 else "train",
            }
        )
    reserve = items[:10]
    visible = sorted(items[10:], key=lambda r: order(r["id"], "display"))
    stats = {
        "screened": len(records),
        "excluded": dict(outcomes),
        "auto_passed": len(accepted),
        "reviewed_passed": len(approved),
        "pilot": dict(Counter(r["split"] for r in visible)),
        "additional_test": len(reserve),
        "phash_exclusion_radius": RADIUS,
        "max_visual_risk_exclusive": RISK_LIMIT,
        "model_sha256": moderation.WEIGHTS,
    }
    write_json("reserve.json", {"version": 1, "items": reserve})
    write_json("screening.json", stats)
    write_json("manifest.json", {"version": 1, "items": visible})
    print(stats)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    records = candidates()
    publish(records, *annotate(records))
