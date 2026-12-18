"""Summarise already measured dev operating points, without ever opening test."""

import csv
import json
from pathlib import Path

METRICS = ("hit5", "mrr10", "ndcg10", "recall10")


def leaders(rows):
    def quality(row):
        return float(row["quality"])

    def allowed(row):
        return float(row["index_ms"]) <= 1000 and float(row["p95_ms"]) <= 50

    def direct(row):
        return row["method"].startswith(("visual-", "mistral-"))

    return {
        "quality": max(rows, key=quality),
        "budget": max(filter(allowed, rows), key=quality),
        "image": max(filter(direct, rows), key=quality),
    }


def dev_rows():
    with Path("results/dev/all_procedures.csv").open() as f:
        return list(csv.DictReader(f))


def superior(a, b):
    """Strict on every metric, without a scalar exchange rate for latency."""
    return all(float(a[k]) > float(b[k]) for k in METRICS) and all(
        float(a[k]) < float(b[k]) for k in ("p95_ms", "index_ms")
    )


def production_plan():
    rows = dev_rows()
    result = leaders(rows)
    visual = result["image"]
    qwen = [x for x in rows if x["method"].startswith("visual-")]
    main = json.loads(Path("experiments/frozen.json").read_text())["production"]
    mistral = json.loads(Path("experiments/mistral_frozen.json").read_text())
    assert result["budget"]["model"] == main["model"]
    assert result["budget"]["method"] == f"{main['vlm']}:{main['method']}:dense"
    assert visual["method"] == mistral["method"] and visual["model"] == "mistral"
    assert len(qwen) == 24 and all(superior(visual, x) for x in qwen)
    return {
        "source": "results/dev/all_procedures.csv",
        "procedures": len(rows),
        "leaders": result,
        "full": ["budget", "image"],
        "qwen_visual_variants_dominated": len(qwen),
    }


if __name__ == "__main__":
    print(json.dumps(production_plan(), indent=2))
