"""Expand a closed, manually reviewed set. Never infer negatives for new items."""

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.build_validation import read_gold


def make():
    gold = read_gold()
    q = pq.read_table("data/queries.parquet").to_pylist()
    names = ["experiments/gold.txt", "experiments/y2.txt"]
    digest = hashlib.sha256(b"".join(Path(f).read_bytes() for f in names)).hexdigest()
    assert digest == Path("experiments/review.sha256").read_text().strip()
    assert len(gold) == 100 and len(q) == 400
    grades = {}
    for path in ["experiments/rel_gold.txt", "experiments/rel_y2.txt"]:
        for line in Path(path).read_text().splitlines():
            key, *extra = line.split()
            assert key not in grades
            grades[key] = {}
            for item in extra:
                id, score = item.split(":")
                assert id in gold and score in ("1", "2")
                grades[key][id] = int(score)
    out = []
    for r in q:
        key = r["query_id"]
        src, j = key.split("-")
        assert src == r["target_meme_id"] and r["query_text"] == gold[src][3 + int(j)]
        for id in sorted(gold):
            out.append(
                dict(
                    query_id=key,
                    meme_id=id,
                    relevance=2 if id == src else grades.get(key, {}).get(id, 0),
                )
            )
    assert not grades.keys() - {r["query_id"] for r in q}
    pq.write_table(pa.Table.from_pylist(out), "data/qrels.parquet")


if __name__ == "__main__":
    make()
