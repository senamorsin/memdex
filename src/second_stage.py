"""Fix a single Edge reranking profile on dev before any test run."""

import csv
import json
import subprocess
import sys
from pathlib import Path


def settings():
    first = json.loads(Path("experiments/frozen.json").read_text())["production"].copy()
    first["mix"] = int(first.pop("method").removeprefix("mix"))
    return first


def run(final):
    params = settings()
    dest = Path("experiments/rerank_frozen.json")
    cmd = [sys.executable, "-m", "src.rerank", "--run-name", "winner"]
    for k, v in params.items():
        cmd.extend(["--" + k, str(v)])
    if final:
        from experiments.seal import verify

        verify(params["model"])
        subprocess.run(cmd + ["--final"], check=True)
        return
    if dest.exists():
        raise FileExistsError(dest)
    subprocess.run(cmd, check=True)
    records = list(csv.DictReader(open("results/rerank/winner/dev.csv")))
    best = max(
        (r for r in records if int(r["top_k"])),
        key=lambda row: (
            sum(float(row[field]) for field in ("hit5", "mrr10", "recall10", "ndcg10")),
            -float(row["p95_ms"]),
        ),
    )
    params.update(top_k=int(best["top_k"]), alpha=float(best["alpha"]))
    dest.write_text(json.dumps(params, indent=2))
    print(params)


if __name__ == "__main__":
    run("--final" in sys.argv)
