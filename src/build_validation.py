"""Build the visually adjudicated sample from pinned source rows."""

import hashlib
import io
import re
import subprocess
from pathlib import Path

import imagehash
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sources = {
    "y": ("yaneivan/memes_caption", "773e57d89fc3e5275a5b91984c30026ca764c06f"),
    "f": ("foldl/rumeme-desc", "ac39b2d465010fa9973aefa4a4559ffd1fd07fe9"),
}


def fetch():
    hashes = {
        Path(path).stem: digest
        for digest, path in (
            line.split() for line in Path("experiments/images.sha256").read_text().splitlines()
        )
    }
    for prefix, (repo, rev) in sources.items():
        subset = {id: sha for id, sha in hashes.items() if id.startswith(prefix)}
        cached = {id: Path(f"data/images/{id}.jpg") for id in subset}
        if all(path.exists() for path in cached.values()):
            for id, path in cached.items():
                image = path.read_bytes()
                assert hashlib.sha256(image).hexdigest() == subset[id], id
                yield id, image
            continue
        local = Path("data/raw", repo.split("/")[0] + ".parquet")
        local.parent.mkdir(exist_ok=True, parents=True)
        for attempt in range(60):
            try:
                parquet = pq.ParquetFile(local)
                break
            except (FileNotFoundError, pa.ArrowInvalid):
                subprocess.run(
                    [
                        "curl",
                        "-fLsS",
                        "-C",
                        "-",
                        f"https://huggingface.co/datasets/{repo}/resolve/{rev}/data/train-00000-of-00001.parquet",
                        "-o",
                        local,
                    ]
                )
        else:
            raise RuntimeError("Incomplete HF snapshot " + repo)
        i = 0
        for batch in parquet.iter_batches(100, columns=["image"]):
            for r in batch.to_pylist():
                id = f"{prefix}{i}"
                if id in subset:
                    image = r["image"]["bytes"]
                    assert hashlib.sha256(image).hexdigest() == subset[id]
                    yield id, image
                i += 1


def read_gold():
    return {
        k: v
        for path in ["experiments/gold.txt", "experiments/y2.txt"]
        for k, *v in (s.split("|") for s in Path(path).read_text().splitlines() if s)
    }


def build(rows, gold, preview=False):
    memes = []
    gt = []
    queries = []
    refs = []
    pairs = []
    Path("data/images").mkdir(parents=True, exist_ok=True)
    for id, b in rows:
        if id not in gold:
            continue
        path = Path(f"data/images/{id}.jpg")
        im = Image.open(io.BytesIO(b))
        assert im.format == "JPEG"
        if path.exists():
            assert b == path.read_bytes()
        else:
            path.write_bytes(b)
        repo, rev = sources[id[0]]
        raw, caption, meaning, *qs = gold[id]
        assert len(qs) == 4, id
        language = ("ru" if re.search("[а-яА-ЯёЁ]", raw) else "en") if raw else None
        ph = imagehash.phash(im)
        for m in memes:
            distance = ph - imagehash.hex_to_hash(m["phash"])
            if distance <= 9:
                pairs.append((id, m["id"], distance))
        memes.append(
            dict(
                id=id,
                image_path=str(path),
                source_url=f"https://huggingface.co/datasets/{repo}/viewer/default/train?row={id[1:]}",
                revision=rev,
                source_row=int(id[1:]),
                sha256=hashlib.sha256(b).hexdigest(),
                phash=str(ph),
                language=language,
            )
        )
        gt.append(dict(id=id, text=raw.replace("/", "\n")))
        refs.append(dict(id=id, caption=caption, meaning=meaning))
        for j, (typ, q) in enumerate(
            zip(["text" if raw else "meaning_extra", "visual", "meaning", "situation"], qs)
        ):
            queries.append(
                dict(
                    query_id=f"{id}-{j}",
                    query_text=q,
                    query_type=typ,
                    target_meme_id=id,
                    split="test" if id in TEST else "dev",
                )
            )
    print("pairs <=9", pairs, "n", len(memes), "blank", sum(not r["text"] for r in gt))
    assert len(set(m["sha256"] for m in memes)) == len(memes) == len(gold)
    if not preview:
        assert len(memes) == 100 and sum(m["id"][0] == "y" for m in memes) == 60
        assert sum(q["split"] == "test" for q in queries) == 160
        assert not any(d <= 4 for _, _, d in pairs)
    for name, records in [
        ("memes", memes),
        ("ocr_ground_truth", gt),
        ("references", refs),
        ("queries", queries),
    ]:
        if preview and name != "memes":
            continue
        target = Path(f"data/{name}.parquet")
        if name == "memes" and target.exists():
            existing = pq.read_table(target)
            if "ocr_raw" in existing.column_names:
                assert {r["id"]: r["sha256"] for r in existing.to_pylist()} == {
                    r["id"]: r["sha256"] for r in memes
                }
                continue
        pq.write_table(
            pa.Table.from_pylist(sorted(records, key=lambda r: r.get("id", r.get("query_id")))),
            target,
        )


TEST = set(
    """y244 y105 y10 y176 y152 y81 y79 y58 y119 y99 y214 y125 y212 y149 y157 y25 y95 y101 y140 y217 y27 y51 y5164 y11 f925 f323 f563 f389 f490 f303 f988 f537 f429 f479 f416 f447 f1596 f494 f478 f1216""".split()
)
if __name__ == "__main__":
    build(fetch(), read_gold())
