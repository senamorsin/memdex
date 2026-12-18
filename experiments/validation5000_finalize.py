"""Assemble a provisional 5,000-image retrieval dataset from visual model outputs."""

import argparse
import collections
import hashlib
import json
import random
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/validation5000")
SIZE = {"dev": 3000, "test": 2000}


def key(text):
    return " ".join(
        unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split()
    )


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=ROOT / "final")
    parser.add_argument("--review", type=Path, action="append", default=[])
    parser.add_argument("--compactions", type=Path)
    args = parser.parse_args()
    manifest = pq.read_table(ROOT / "images.parquet").to_pylist()
    base = {r["id"]: r for r in manifest}
    reserve = pq.read_table("data/full/memes.parquet").to_pylist()
    records = {r["id"]: r for r in reserve}
    old = pq.read_table("data/memes.parquet", columns=["sha256", "phash"]).to_pylist()
    old_sha = {r["sha256"] for r in old}
    old_hashes = [int(r["phash"], 16) for r in old]
    excluded = set(
        pq.read_table("data/full/training_exclusions.parquet", columns=["id"])
        .column("id")
        .to_pylist()
    )

    candidates = {}
    for path in args.input:
        for row in jsonl(path):
            if (
                row.get("status") == "ok"
                and isinstance(row.get("id"), str)
                and isinstance(row.get("query"), str)
                and key(row["query"])
            ):
                candidates[row["id"]] = {
                    "query": row["query"].strip(),
                    "origin": row.get("model") or path.stem,
                    "reviewed": False,
                    "lexical_support": row.get("support"),
                }
    manual = pq.read_table(ROOT / "queries_in_progress.parquet").to_pylist()
    for row in manual:
        ident = row["target_meme_id"]
        if ident not in base or row["split"] != base[ident]["split"]:
            raise ValueError(f"Manual entry {ident} does not match the manifest")
        candidates[ident] = {
            "query": row["query_text"].strip(),
            "origin": "manual",
            "reviewed": True,
        }
    rejected = set()
    for path in args.review:
        for row in jsonl(path):
            ident, verdict = row.get("id"), row.get("verdict")
            if verdict not in {"ok", "reject"}:
                raise ValueError(f"Unknown review verdict for {ident}")
            if verdict == "reject":
                rejected.add(ident)
            elif ident not in candidates and not row.get("query"):
                continue
            else:
                query = row.get("query") or candidates[ident]["query"]
                if not isinstance(query, str) or not key(query):
                    raise ValueError(f"Empty review query for {ident}")
                candidates[ident] = {
                    "query": query.strip(),
                    "reviewed": True,
                    "origin": "manual_review",
                }
    for ident in rejected:
        candidates.pop(ident, None)

    valid = {}
    for ident, entry in candidates.items():
        r = records.get(ident)
        if (
            not r
            or ident in excluded
            or r["sha256"] in old_sha
            or not Path(r["image_path"]).is_file()
        ):
            continue
        h = int(r["phash"], 16)
        if any((h ^ old_h).bit_count() <= 6 for old_h in old_hashes):
            continue
        valid[ident] = entry

    selected = {"dev": [], "test": []}
    seen = set()
    seen_sha = set()
    hashes = {"dev": [], "test": []}

    def add(ident, split):
        entry = valid[ident]
        normalized = key(entry["query"])
        if (
            normalized in seen
            or records[ident]["sha256"] in seen_sha
            or len(selected[split]) == SIZE[split]
        ):
            return False
        h = int(records[ident]["phash"], 16)
        opposite = "test" if split == "dev" else "dev"
        if any((h ^ other).bit_count() <= 6 for other in hashes[opposite]):
            return False
        selected[split].append(ident)
        hashes[split].append(h)
        seen.add(normalized)
        seen_sha.add(records[ident]["sha256"])
        return True

    # Manual labels have priority over model output, even for duplicate queries.
    originals = [i for i in base if i in valid]
    originals.sort(key=lambda i: (not valid[i]["reviewed"], i))
    for ident in originals:
        add(ident, base[ident]["split"])
    available = sorted(i for i in valid if i not in base)
    random.Random(20261218).shuffle(available)
    available.sort(
        key=lambda ident: (
            not valid[ident]["reviewed"],
            -(valid[ident].get("lexical_support") or 0.0),
            len(valid[ident]["query"].split()),
        )
    )
    for ident in available:
        for split in sorted(
            SIZE, key=lambda x: 1 - len(selected[x]) / SIZE[x], reverse=True
        ):
            if add(ident, split):
                break

    missing = {s: SIZE[s] - len(selected[s]) for s in SIZE}
    if any(missing.values()):
        print(
            json.dumps(
                {
                    "status": "incomplete",
                    "missing": missing,
                    "available_model_ids": len(valid),
                },
                ensure_ascii=False,
            )
        )
        return 2

    all_ids = selected["dev"] + selected["test"]
    if args.compactions:
        selected_ids = set(all_ids)
        for row in sorted(jsonl(args.compactions), key=lambda r: r["id"]):
            ident, short = row["id"], row["to"]
            if ident not in selected_ids:
                continue
            entry = valid[ident]
            normalized = key(short)
            if entry["reviewed"] or entry["query"] != row["from"] or normalized in seen:
                continue
            seen.remove(key(entry["query"]))
            seen.add(normalized)
            entry.update(
                query=short,
                original_query=row["from"],
                origin="lfm3_compact",
                lexical_support=row["support"],
            )
    parents = list(range(len(all_ids)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    all_hashes = [int(records[ident]["phash"], 16) for ident in all_ids]
    for i, current in enumerate(all_hashes):
        for j in range(i):
            if (current ^ all_hashes[j]).bit_count() <= 6:
                a, b = find(i), find(j)
                if a != b:
                    parents[a] = b
    groups = collections.defaultdict(list)
    for i, ident in enumerate(all_ids):
        groups[find(i)].append(ident)
    group_ids = {ident: min(group) for group in groups.values() for ident in group}

    memes, queries, expected, qrels = [], [], [], []
    for split in ("dev", "test"):
        for ident in selected[split]:
            r = dict(records[ident])
            r.update(split=split, phash_group=group_ids[ident])
            memes.append(r)
            entry = valid[ident]
            query_id = "v5k_" + hashlib.sha256(ident.encode()).hexdigest()[:20]
            queries.append(
                {
                    "query_id": query_id,
                    "query_text": entry["query"],
                    "target_meme_id": ident,
                    "split": split,
                    "query_type": "unknown",
                    "query_origin": entry["origin"],
                    "visually_reviewed": entry["reviewed"],
                    "lexical_support": entry.get("lexical_support"),
                    "original_query_text": entry.get("original_query"),
                }
            )
            expected.append(
                {
                    "query_id": query_id,
                    "meme_id": ident,
                    "visually_reviewed": entry["reviewed"],
                }
            )
            if entry["reviewed"]:
                qrels.append({"query_id": query_id, "meme_id": ident, "relevance": 2})

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("memes", memes), ("queries", queries), ("expected", expected)):
        pq.write_table(
            pa.Table.from_pylist(rows),
            args.out / (name + ".parquet"),
            compression="zstd",
        )
    schema = pa.schema(
        [("query_id", pa.string()), ("meme_id", pa.string()), ("relevance", pa.int64())]
    )
    pq.write_table(
        pa.Table.from_pylist(qrels, schema=schema),
        args.out / "qrels.parquet",
        compression="zstd",
    )
    lengths = [len(q["query_text"].split()) for q in queries]
    stats = {
        "total": len(queries),
        "split": {s: len(selected[s]) for s in SIZE},
        "replacements": sum(
            i not in base for values in selected.values() for i in values
        ),
        "origins": dict(collections.Counter(q["query_origin"] for q in queries)),
        "reviewed": len(qrels),
        "reviewed_per_split": dict(
            collections.Counter(q["split"] for q in queries if q["visually_reviewed"])
        ),
        "word_counts": dict(collections.Counter(lengths)),
    }
    (args.out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
