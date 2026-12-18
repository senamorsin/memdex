"""Select 5,000 corpus images and keep pHash neighbours in one split."""

import collections
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261218
RADIUS = 6
OUT = Path("data/validation5000")


def build():
    full = pq.read_table("data/full/memes.parquet").to_pylist()
    old = pq.read_table("data/memes.parquet", columns=["sha256", "phash"]).to_pylist()
    old_hashes = [int(x["phash"], 16) for x in old]
    old_sha = {x["sha256"] for x in old}
    excluded = set(pq.read_table("data/full/training_exclusions.parquet", columns=["id"]).column("id").to_pylist())
    eligible = [r for r in full if r["id"] not in excluded and r["sha256"] not in old_sha
                and all((int(r["phash"], 16) ^ h).bit_count() > RADIUS for h in old_hashes)
                and Path(r["image_path"]).is_file()]
    eligible.sort(key=lambda r: r["id"])
    rng = random.Random(SEED)
    chosen = rng.sample(eligible, 5000)
    parents = list(range(len(chosen)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    hashes = [int(r["phash"], 16) for r in chosen]
    for i, current in enumerate(hashes):
        for j in range(i):
            if (current ^ hashes[j]).bit_count() <= RADIUS:
                a, b = find(i), find(j)
                if a != b:
                    parents[a] = b
    grouped = collections.defaultdict(list)
    for i in range(len(chosen)):
        grouped[find(i)].append(i)
    groups = list(grouped.values())
    rng.shuffle(groups)
    # Assign larger groups first, reserving singleton groups to hit exact sizes.
    groups.sort(key=len, reverse=True)
    remaining = {"dev": 3000, "test": 2000}
    for group in groups:
        options = [s for s in remaining if remaining[s] >= len(group)]
        if not options:
            raise RuntimeError("Cannot assign groups to exact split sizes")
        split = max(options, key=lambda s: remaining[s])
        group_id = min(chosen[i]["id"] for i in group)
        for i in group:
            chosen[i]["split"] = split
            chosen[i]["phash_group"] = group_id
        remaining[split] -= len(group)
    assert remaining == {"dev": 0, "test": 0}
    chosen.sort(key=lambda r: r["id"])
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(chosen), OUT / "images.parquet", compression="zstd")
    info = {"seed": SEED, "phash_distance": RADIUS, "eligible": len(eligible),
            "excluded_total": len(full) - len(eligible), "selected": len(chosen),
            "dev": 3000, "test": 2000, "phash_groups": len(groups),
            "max_group_size": max(map(len, groups))}
    (OUT / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    build()
