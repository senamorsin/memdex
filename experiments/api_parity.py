"""Compare the local GPU server's validation Top-10s to the offline dev run."""

import json
from pathlib import Path
import pyarrow.parquet as pq


def load(file):
    return json.loads(Path(file).read_text())


cfg = load("experiments/frozen.json")["production"]
edge = load("experiments/rerank_frozen.json")
methods = {
    "auto": cfg["vlm"] + ":" + cfg["method"] + ":dense",
    "rrf": cfg["ocr"] + ":rrf",
    "bm25": cfg["ocr"] + ":lemma",
    "desc": cfg["vlm"] + ":dense",
    "ocr": cfg["ocr"] + ":dense",
}


def lookup(path, filters):
    return {
        r["query_id"]: r["ids"][:10]
        for r in pq.read_table(path, filters=filters, columns=["ids", "query_id"]).to_pylist()
    }


rankings = {
    k: lookup("results/dev/" + cfg["model"] + "/rankings.parquet", [("method", "=", v)])
    for k, v in methods.items()
}
for name in ["vision", "mistral"]:
    method = load("experiments/" + name + "_frozen.json")["method"]
    rankings[name] = lookup("results/" + name + "/dev_rankings.parquet", [("method", "=", method)])
rankings["rerank"] = lookup(
    "results/rerank/winner/dev_rankings.parquet",
    [("top_k", "=", edge["top_k"]), ("alpha", "=", edge["alpha"])],
)
samples = load("results/validation/api_samples.json")
out = {}
assert len(samples) == 640
for mode, expected in rankings.items():
    pairs = [(row["ids"], expected[row["query_id"]]) for row in samples if row["mode"] == mode]
    assert len(pairs) == 80
    out[mode] = dict(
        same_list=sum(a == b for a, b in pairs),
        same_set=sum(set(a) == set(b) for a, b in pairs),
        same_first=sum(a[:1] == b[:1] for a, b in pairs),
        n=len(pairs),
    )
print(out)
Path("results/validation/parity.json").write_text(json.dumps(out, indent=2))
