"""Common-task macro averages, dated per submission. Does not mix 23, 27 and 29."""

import csv
import json
import statistics
from pathlib import Path

base = Path(__file__).parent
rows = [json.loads(line) for line in (base / "lite.jsonl").read_text().splitlines()]
common = sorted(set.intersection(*(set(r["scores"]["datasets"]) for r in rows)))
assert len(common) == 23
stats = []
for r in rows:
    tasks = r["scores"]["datasets"]
    stats.append(
        {k: r[k] for k in ["model_id", "type", "date", "verified", "source_url"]}
        | dict(
            tasks=len(tasks), common=len(common), original_ndcg=r["scores"]["average"]["NDCG@10"]
        )
        | {
            key: round(statistics.mean(tasks[t][key] for t in common), 6)
            for key in ["NDCG@10", "MRR@10", "MAP@10", "Recall@10", "P@1", "Recall@100"]
        }
    )
with (base / "rusbeir23.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=stats[0].keys())
    writer.writeheader()
    writer.writerows(sorted(stats, key=lambda r: -r["NDCG@10"]))
(base / "common23.txt").write_text("\n".join(common) + "\n")
