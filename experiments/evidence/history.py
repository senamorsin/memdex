"""Verify HF MTEB scores against source JSON and date the file's latest public change."""

import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

base = Path(__file__).parent
repo = "embeddings-benchmark/results"
snapshot = "2026-12-17T14:01:12Z"
records = []
text_names = {
    "BAAI/bge-m3",
    "Snowflake/snowflake-arctic-embed-l-v2.0",
    "intfloat/multilingual-e5-small",
    "sergeyzh/rubert-mini-frida",
    "ai-sage/Giga-Embeddings-instruct-480M-0826",
    "Quakeer444/Kasya-embed-150M",
}
for panel, tasks in [
    (
        "retrieval",
        {
            "RuBQ": ("RuBQRetrieval", "test", "default"),
            "MIRACL": ("MIRACLRetrievalHardNegatives.v2", "dev", "ru"),
            "RIA": ("RiaNewsRetrievalHardNegatives.v2", "test", "default"),
        },
    ),
    (
        "rerank",
        {"RuBQ": ("RuBQReranking", "test", "default"), "MIRACL": ("MIRACLReranking", "dev", "ru")},
    ),
    (
        "visual",
        {
            "XM3600": ("XM3600T2IRetrieval", "test", "ru"),
            "XFlickr": ("XFlickr30kCoT2IRetrieval", "test", "ru"),
        },
    ),
]:
    for i, row in enumerate(csv.DictReader(open(base / f"mteb_{panel}.csv"))):
        if panel == "retrieval" and row["model"] not in text_names and i >= 3:
            continue
        if panel == "rerank" and i not in (0, 3):
            continue
        if panel == "visual" and i >= 3:
            continue
        for key, (task, split, subset) in tasks.items():
            name = row["model"].replace("/", "__")
            path = f"results/{name}/{row['revision']}/{task}.json"
            records.append(
                dict(
                    model=row["model"],
                    revision=row["revision"],
                    task=task,
                    split=split,
                    subset=subset,
                    hf_score=float(row[key]),
                    path=path,
                )
            )


def fetch(url, params=None):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=45)
            if r.status_code == 403:
                raise RuntimeError("github rate limited")
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(3)


def verify(row):
    row = row.copy()
    dst = base / "commits" / (hashlib.sha256(row["path"].encode()).hexdigest()[:20] + ".json")
    dst.parent.mkdir(exist_ok=True)
    if dst.exists():
        return json.loads(dst.read_text())
    try:
        version = fetch(
            "https://api.github.com/repos/" + repo + "/commits",
            dict(path=row["path"], until=snapshot, per_page=1),
        ).json()[0]
        commit = version["sha"]
        row.update(commit=commit, date=version["commit"]["committer"]["date"][:10])
        raw = fetch("https://raw.githubusercontent.com/" + repo + "/" + commit + "/" + row["path"])
        data = raw.json()
        scores = data["scores"][row["split"]]
        match = [
            r
            for r in scores
            if r.get("hf_subset", "default") == row["subset"]
            or (len(scores) == 1 and row["subset"] == "default")
        ]
        assert len(match) == 1, [r.get("hf_subset") for r in scores][:20]
        score = match[0]
        verified = abs(score["main_score"] - row["hf_score"]) < 1e-6
        metrics = [
            k
            for k, v in score.items()
            if isinstance(v, (float, int)) and abs(v - row["hf_score"]) < 1e-6 and k != "main_score"
        ]
        row.update(
            verified=verified,
            matching_metrics=" ".join(metrics),
            version=data["mteb_version"],
            dataset_revision=data["dataset_revision"],
            sha256=hashlib.sha256(raw.content).hexdigest(),
        )
        if verified:
            dst.write_text(json.dumps(row, indent=2))
    except Exception as e:
        row["error"] = str(e)[:120]
    print(
        row["model"],
        row["task"],
        row.get("date"),
        row.get("verified"),
        row.get("error"),
        flush=True,
    )
    return row


with ThreadPoolExecutor(max_workers=3) as pool:
    out = list(pool.map(verify, records))
with open(base / "mteb_history.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=sorted({k for r in out for k in r}))
    writer.writeheader()
    writer.writerows(out)
