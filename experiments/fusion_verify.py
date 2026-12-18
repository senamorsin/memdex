"""Replay both folds using the serving class on exactly the chosen 5,000 IDs.
Uses saved query vectors and exact INT8 scores. Does not call the live site.
"""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.fusion5000 import LOCK, load, start
from src.fusion import HybridIndex
from src.vision import unit


def replay(split):
    profile = load(LOCK)
    q, ids, out = start(split)
    allowed = set(ids)
    matrices = {}
    for channel in ("nf_ocr", "nf_desc", "nf_caption", "image"):
        keys = []
        blocks = []
        for scope in ("validation", "full"):
            root = Path("artifacts/embeddings")
            path = (
                root / "mistral" / scope
                if channel == "image"
                else root / scope / "nf4" / channel[3:]
            )
            selected = [
                (i, k) for i, k in enumerate(load(path / "ids.json")) if k in allowed
            ]
            indices, part = zip(*selected, strict=True)
            keys.extend(part)
            blocks.append(np.load(path / "vectors.npy", mmap_mode="r")[list(indices)])
        matrices[channel] = keys, np.concatenate(blocks)
    index = HybridIndex(profile, ids, matrices)
    texts = np.load(out / "nf4-queries.npy")
    images = np.load(out / "mistral-queries.npy")
    logs = pq.read_table(out / "edge.parquet").to_pylist()
    candidates = pq.read_table(out / "candidates.parquet").to_pylist()
    auto = pq.read_table(out / "auto.parquet").to_pylist()
    verified = 0

    class Recorded:
        def score(self, text, items, records):
            return np.array([records[k] for k in items], dtype=np.float32)

    for i, x in enumerate(q):
        keys, scores = index.retrieve(texts[i], unit(images[i], 1024))
        assert (
            x["query_id"]
            == logs[i]["query_id"]
            == auto[i]["query_id"]
            == candidates[i]["query_id"]
        )
        assert keys == candidates[i]["ids"]
        raw = dict(zip(logs[i]["ids"], logs[i]["scores"], strict=True))
        items = index.rerank(x["query_text"], keys, scores, Recorded(), raw)
        assert (
            items == auto[i]["ids"] and items[0] == keys[0] and len(set(items)) == 100
        )
        verified += 1
    print(split, verified, "candidate and final top-100 lists match")


if __name__ == "__main__":
    replay("dev")
    replay("test")
