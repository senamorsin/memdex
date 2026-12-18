"""Create a local-only, unlabelled preference pilot. Reads no visitor records."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_metrics import DATA

OUT = Path("results/planning")
SEED = 81731


def pilot():
    # Keep one occurrence per image, language-matched pairs, plus a random
    # quarter of the pairs to avoid always comparing lookalikes.
    rng = random.Random(SEED)
    by_language = defaultdict(list)
    allowed = {
        r["id"]
        for r in pq.read_table(
            "data/full/facets.parquet", columns=["id", "visible"]
        ).to_pylist()
        if r["visible"]
    }
    reviewed = {
        r["target_meme_id"]
        for r in pq.read_table(
            DATA / "queries.parquet",
            columns=["target_meme_id"],
            filters=[("split", "=", "dev"), ("visually_reviewed", "=", True)],
        ).to_pylist()
    }
    verified = {
        r["meme_id"]
        for r in pq.read_table(
            DATA / "qrels.parquet", columns=["meme_id", "relevance"]
        ).to_pylist()
        if r["relevance"] == 2
    }
    groups = set()
    for r in pq.read_table(
        DATA / "memes.parquet",
        columns=["id", "language", "phash_group"],
        filters=[("split", "=", "dev")],
    ).to_pylist():
        if (
            r["id"] in (allowed & reviewed & verified)
            and r["phash_group"] not in groups
        ):
            by_language[r["language"]].append(r["id"])
            groups.add(r["phash_group"])
    folder = Path("artifacts/embeddings/full/nf4/desc")
    mapping = {
        k: i for i, k in enumerate(json.loads((folder / "ids.json").read_text()))
    }
    matrix = np.load(folder / "vectors.npy", mmap_mode="r")
    pairs = []
    for language, ids in sorted(by_language.items()):
        ids.sort()
        rng.shuffle(ids)
        embs = np.asarray(matrix[[mapping[k] for k in ids]], np.float32)
        embs /= np.maximum(1e-8, np.linalg.norm(embs, axis=1, keepdims=True))
        sim = embs @ embs.T
        remaining = list(range(len(ids)))
        while len(remaining) >= 2:
            i = remaining.pop()
            local = rng.random() < 0.75
            j = (
                max(remaining, key=lambda t: sim[i, t])
                if local
                else rng.choice(remaining)
            )
            remaining.remove(j)
            a, b = ids[i], ids[j]
            pair_id = hashlib.sha256((a + b).encode()).hexdigest()[:16]
            pairs.append(
                {
                    "id": pair_id,
                    "a": a,
                    "b": b,
                    "language": language,
                    "pairing": "near" if local else "random",
                }
            )
    rng.shuffle(pairs)
    assert len({k for p in pairs for k in (p["a"], p["b"])}) == len(pairs) * 2
    return pairs


if __name__ == "__main__":
    pairs = pilot()
    payload = json.dumps(pairs, separators=(",", ":")).replace("<", "\\u003c")
    version = hashlib.sha256(payload.encode()).hexdigest()[:16]
    template = Path("experiments/quality_pilot.html").read_text()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "quality_pilot.html").write_text(
        template.replace("__PAIRS__", payload).replace("__VERSION__", version)
    )
    (OUT / "quality_pairs.json").write_text(
        json.dumps({"version": version, "pairs": pairs}, indent=2)
    )
    print("Unlabelled pairs", len(pairs), version)
