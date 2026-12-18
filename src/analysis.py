"""Final breakdowns and paired bootstrap at image (not query) level."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.evaluate import save_csv


def analyze(split="test"):
    root = Path("results") / split
    chosen = json.loads(Path("experiments/frozen.json").read_text())["production"]
    model = chosen["model"]
    ocr = chosen["ocr"]
    vlm = chosen["vlm"]
    key = vlm + ":" + chosen["method"] + ":dense"
    qs = {
        r["query_id"]: r
        for r in pq.read_table("data/queries.parquet", filters=[("split", "=", split)]).to_pylist()
    }
    truth = {r["id"]: r["text"] for r in pq.read_table("data/ocr_ground_truth.parquet").to_pylist()}
    ranks = pq.read_table(root / model / "rankings.parquet").to_pylist()
    names = ["raw", "norm", "lemma", "dense", "rrf"]
    methods = [ocr + ":" + name for name in names] + [
        vlm + ":lemma",
        vlm + ":dense",
        vlm + ":all",
        key,
    ]
    fields = ["hit5", "mrr10", "ndcg10", "recall10", "target5", "target10", "target_mrr"]
    breakdown = []
    by_method = {}
    for m in methods:
        batch = [r for r in ranks if r["method"] == m]
        assert len(batch) == len(qs)
        by_method[m] = batch
        for group in ["all", "text", "visual", "meaning", "situation", "without_text"]:
            rows = []
            for row in batch:
                q = qs[row["query_id"]]
                if group in ("all", q["query_type"].replace("_extra", "")) or (
                    group == "without_text" and not truth[q["target_meme_id"]]
                ):
                    rows.append(row)
            breakdown.append(
                dict(
                    method=m,
                    group=group,
                    n=len(rows),
                    **{field: np.mean([r[field] for r in rows]) for field in fields},
                )
            )
    save_csv(root / "breakdown.csv", breakdown)
    failures = []
    for r in by_method[key]:
        if not r["target5"]:
            failures.append(
                {
                    **qs[r["query_id"]],
                    "top_5": " ".join(r["ids"][:5]),
                    "hit5": r["hit5"],
                    "ndcg10": r["ndcg10"],
                }
            )
    if failures:
        save_csv(root / "errors.csv", failures)
    ids = sorted({q["target_meme_id"] for q in qs.values()})
    bootstrap = np.random.default_rng(42).integers(0, len(ids), size=(10000, len(ids)))

    def samples(method):
        return np.array(
            [
                np.mean(
                    [
                        row["ndcg10"]
                        for row in by_method[method]
                        if qs[row["query_id"]]["target_meme_id"] == id
                    ]
                )
                for id in ids
            ]
        )[bootstrap].mean(axis=1)

    best = samples(key)
    intervals = {
        label: np.quantile(sample, [0.025, 0.975]).tolist()
        for label, sample in [
            ("ndcg10", best),
            ("delta_ocr_dense", best - samples(ocr + ":dense")),
            ("delta_desc_dense", best - samples(vlm + ":dense")),
        ]
    }
    (root / "bootstrap.json").write_text(json.dumps(intervals, indent=2))
    print(intervals)


if __name__ == "__main__":
    analyze()
