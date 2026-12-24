"""Read-only coverage check for the local Sirius catalogue."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAITS = "absurd irony postirony self_irony relatable aggression context lore colloquial text_density lo_fi surreal".split()


def keys(frame):
    return set(zip(frame.id, frame.sha256))


def main():
    meta = pd.read_parquet(ROOT / "All_memes/metadata.parquet")
    safe = keys(meta[meta.allowed.eq(True) & meta.truth.eq("SAFE")])
    humor = pd.read_csv(ROOT / "HumorFull/combined.csv")
    scores = humor[TRAITS].apply(pd.to_numeric, errors="coerce")
    valid = scores.ge(0).all(axis=1) & scores.le(1).all(axis=1)
    labeled = keys(humor[valid & ~humor.id.duplicated(False)]) & safe
    pop = pd.read_csv(ROOT / "Telegram-Popularity/safe_initial.csv")
    initial = keys(pop[pop.popularity_initial.between(0, 1) & ~pop.id.duplicated(False)])
    vectors, duplicates = set(), set()
    for path in sorted((ROOT / "giga embeddings").glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            ids, hashes = data["id"].astype(str), data["sha256"].astype(str)
            matrix = data["desc"].astype(np.float32)
            if matrix.shape != (len(ids), 2048) or len(ids) != len(hashes):
                raise ValueError(path.name)
            norms = np.linalg.norm(matrix, axis=1)
            for key, norm in zip(zip(ids, hashes), norms):
                if key in safe and np.isfinite(norm) and norm > 0:
                    if key in vectors:
                        duplicates.add(key)
                    vectors.add(key)
    unique = vectors - duplicates
    ready = unique & labeled
    print(f"SAFE {len(safe)}, humor {len(labeled)}, desc {len(unique)}, duplicate desc {len(duplicates)}")
    print(f"Search/feed {len(unique)}, with humor {len(ready)}, pending humor {len(unique - labeled)}, missing popularity {len(unique - initial)}")
    if not unique:
        raise SystemExit("No usable semantic vectors")


if __name__ == "__main__":
    main()
