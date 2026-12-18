"""Matched Russian MTEB panels. No imputation, revision mixing or score rescaling."""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

base = Path(__file__).parent
rows = pq.read_table("data/raw/mteb/ru.parquet").to_pylist()


def panel(name, fields):
    data = defaultdict(dict)
    for r in rows:
        key = (r["task_name"], r["split"], r["subset"])
        if (
            key not in fields
            or r["language"] != ["rus-Cyrl"]
            or not r["is_public"]
            or r["_experiment_id"]
        ):
            continue
        model = r["model_name"], r["model_revision"]
        field = fields[key]
        assert field not in data[model], (model, field)
        data[model][field] = r
    out = []
    for (model, rev), entries in data.items():
        if len(entries) != len(fields):
            continue
        scores = {k: entries[k]["score"] for k in fields.values()}
        out.append(
            dict(
                model=model,
                revision=rev,
                macro=statistics.mean(scores.values()),
                **scores,
                trained_on=" ".join(k for k in scores if entries[k]["trained_on"]),
            )
        )
    out.sort(key=lambda r: -r["macro"])
    with open(base / (name + ".csv"), "w") as f:
        writer = csv.DictWriter(f, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)
    print(name, len(out))


panel(
    "mteb_retrieval",
    {
        ("RuBQRetrieval", "test", "default"): "RuBQ",
        ("MIRACLRetrievalHardNegatives.v2", "dev", "ru"): "MIRACL",
        ("RiaNewsRetrievalHardNegatives.v2", "test", "default"): "RIA",
    },
)
panel(
    "mteb_rerank",
    {("RuBQReranking", "test", "default"): "RuBQ", ("MIRACLReranking", "dev", "ru"): "MIRACL"},
)
panel(
    "mteb_visual",
    {
        ("XM3600T2IRetrieval", "test", "ru"): "XM3600",
        ("XFlickr30kCoT2IRetrieval", "test", "ru"): "XFlickr",
    },
)
