"""Reproduce the external reranking and hybrid tables from pinned HF Spaces."""
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess

CACHE = Path("data/raw/rerank")
CACHE.mkdir(exist_ok=True, parents=True)
REV = {
    "rusBEIR": ("kaengreg/rusBEIR", "2d78ee50b9e6b1d4075f18606dd0965686af3d81", "2026-08-11"),
    "rusBEIR-lite": ("sergeyzh/rusBEIR-lite", "a8fb7255285e52ef1eefbecd0399cb4a1517db2e", "2026-12-11"),
    "NanoBEIR": ("vespa-engine/nanobeir-hybrid-evaluation", "8d4d34df7501ac33db91dc5917f3488c5b5deb03", "2026-10-12"),
}
METRICS = ("NDCG@10", "MRR@10", "Recall@10", "MAP@10", "P@5")


def source(board, relpath, filename):
    space, revision, date = REV[board]
    url = f"https://huggingface.co/spaces/{space}/raw/{revision}/{relpath}"
    path = CACHE / filename
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        subprocess.run(["curl", "-fsSL", "--retry", "5", url, "-o", str(tmp)], check=True)
        tmp.replace(path)
    return path.read_text(), {"source": url, "snapshot_date": date}


def save(name, rows):
    with open(f"experiments/{name}.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    tasks = source("rusBEIR-lite", "datasets.json", "lite-datasets.json")[0]
    subset = [r["name"] for r in json.loads(tasks)]
    assert len(set(subset)) == 23
    rows = []
    for board, relpath, file in [
        ("rusBEIR", "data/results.jsonl", "results.jsonl"),
        ("rusBEIR-lite", "results.jsonl", "lite-results.jsonl"),
    ]:
        raw, provenance = source(board, relpath, file)
        for n, line in enumerate(raw.splitlines(), start=1):
            row = json.loads(line)
            ds = row["scores"]["datasets"]
            data = subset if board.endswith('lite') else list(ds)
            assert len(data) == (23 if board.endswith('lite') else 29)
            values = {k: round(mean(ds[d][k] for d in data), 5) for k in METRICS}
            if len(ds) == len(data):
                assert all(abs(values[k] - row["scores"]["average"][k]) < 0.00002 for k in METRICS)
            rows.append(dict(board=board, n_tasks=len(data), model=row["model_id"], row_date=row["date"],
                             stage=row.get("type"), top_k=row.get("rerank_top_k"), **values,
                             verified_by_board=row.get("verified"), line=n, **provenance))
    save("rerank_fresh", rows)
    models, provenance = source("NanoBEIR", "models.json", "vespa-models.json")
    rows = []
    for model in json.loads(models):
        size = model["maxDim"]
        suffix = f"_{size}_float" if size else "_float"
        values = {k: model["scores"].get(k + suffix) for k in ("semantic", "fusion", "atan_norm", "norm_linear")}
        rows.append(dict(model=model["id"], dim=size, metric="NDCG@10", **values, **provenance))
    save("hybrid_fresh", rows)


if __name__ == "__main__":
    main()
