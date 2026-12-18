"""Reproduce the external scores for Qwen3-VL-Embedding-2B from immutable revisions."""

import csv
import json
from pathlib import Path
from statistics import mean
import subprocess

import pyarrow.parquet as pq

MODEL = "Qwen/Qwen3-VL-Embedding-2B"
REV = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
CACHE = Path("data/raw/qv")
MMEB = "https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/raw/"
INITIAL = "efe9d2fba61f128adf008d415d120745c502fb82"
DECEMBER = "23bbcbfd673cbeb3ecb3849652bde14b9a8b77db"
MTEB = "https://raw.githubusercontent.com/embeddings-benchmark/results/"
MEMES = ("2026-05-25", "94cc8301d759dd06a22cce1545196bab0e986c4a")
HR = ("2026-07-05", "d530b9e47ac456b2f5316415d426d4c3c9ee9f02")
RANK = ("2026-10-15", "5f216b2161dd85894e2aeb7ff49f9bd074628853")
NEMOTRON = ("2026-10-17", "4bb41ddfad0c77dcee869e531af6711b86e1a12e")
BGE = ("2026-10-18", "f97b95c0b5a4b098b77f4b8abdc7a03de0405d1a")
MTEB_FILES = [
    ("av-t2v", "AVMemeExamT2VRetrieval", MEMES),
    ("av-v2t", "AVMemeExamV2TRetrieval", MEMES),
    ("av-qa", "AVMemeExamVideoCentricQA", MEMES),
    ("av-cls", "AVMemeVideoClassification", MEMES),
    ("av-zs", "AVMemeVideoZeroShot", MEMES),
    ("vi-hr", "Vidore3HrRetrieval.v2", HR),
    ("vi-bm25", "Vidore3HrBM25sReranking.v2", RANK),
    ("vi-qv", "Vidore3HrQwen3VLEmbedding2BReranking.v2", RANK),
    ("vi-ne", "Vidore3HrNemotron35Embed8BReranking.v2", NEMOTRON),
    ("vi-bge", "Vidore3HrBGEm3Reranking.v2", BGE),
]
IMAGE_RET = [
    "VisDial", "CIRR", "VisualNews_t2i", "VisualNews_i2t", "MSCOCO_t2i", "MSCOCO_i2t",
    "NIGHTS", "WebQA", "FashionIQ", "Wiki-SS-NQ", "OVEN", "EDIS",
]
COLUMNS = ["Hit@1", "Hit@5", "MRR@10", "NDCG@10", "Recall@10", "MAP@10"]
KEYS = {
    "MMEB": ["hit@1", "hit@5", "mrr@10", "ndcg_exponential@10", "recall@10", "map@10"],
    "MTEB": ["hit_rate_at_1", "hit_rate_at_5", "mrr_at_10", "ndcg_at_10", "recall_at_10", "map_at_10"],
}


def download(name, url):
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        subprocess.run(["curl", "-fsSL", "--retry", "5", url, "-o", str(tmp)], check=True)
        tmp.replace(path)
    return path.read_text()


def metrics(board, scores):
    return {col: round(scores[key], 7) if key in scores else None
            for col, key in zip(COLUMNS, KEYS[board])}


def image_scores():
    path = "/scores/Qwen3-VL-Embedding-2B.json"
    initial = json.loads(download("mmeb-jan08.json", MMEB + INITIAL + path))
    snapshot = json.loads(download("mmeb-qv.json", MMEB + DECEMBER + path))
    data = snapshot["metrics"]["image"]
    assert snapshot["metadata"]["data_source"] == "Self-Reported"
    assert initial["metrics"]["image"] == data
    text = download("mmeb-rows.csv", MMEB + DECEMBER + "/rankings/image_ranking.csv")
    row = next(r for r in csv.DictReader(text.splitlines()) if r["Name"] == MODEL.split("/")[1])
    assert len(data) == 36 and "MCMR" not in data and float(row["MCMR"]) == 0
    assert round(mean([data[k]["hit@1"] * 100 for k in IMAGE_RET] + [0.0]), 2) == float(row["I-RET"])
    print("MMEB Image-V2, I-RET, I-RET including missing MCMR as 0 (%):",
          row["Image-V2 (36)"], round(mean(data[k]["hit@1"] * 100 for k in IMAGE_RET), 2), row["I-RET"])
    for key in IMAGE_RET + ["HatefulMemes", "TextVQA"]:
        yield dict(board="MMEB", task=key, subset="image", main_metric="Hit@1",
                   main_score=data[key]["hit@1"], **metrics("MMEB", data[key]),
                   published_utc="2026-01-08", version="V2", url=MMEB + INITIAL + path)


def mteb_scores():
    parts = sorted(Path("data/raw/mteb").glob("train*.parquet"))
    assert len(parts) == 4, "Expected the four mteb/results shards from 26940fe3"
    rows = [r for f in parts for r in pq.read_table(f, filters=[("model_name", "=", MODEL)]).to_pylist()]
    assert len(rows) == 454 and {r["model_revision"] for r in rows} == {REV}
    russian = [r for r in rows if "rus-Cyrl" in r["language"]]
    print(f"MTEB: {len(rows)} rows, {len(set(r['task_name'] for r in rows))} tasks.")
    print("Rows with rus-Cyrl (number of languages):", [(r["task_name"], len(r["language"])) for r in russian])
    for name, task, (date, commit) in MTEB_FILES:
        url = f"{MTEB}{commit}/results/{MODEL.replace('/', '__')}/{REV}/{task}.json"
        data = json.loads(download(name + ".json", url))
        assert data["task_name"] == task
        for score in data["scores"]["test"]:
            subset = score["hf_subset"]
            hf, = [r for r in rows if r["task_name"] == task and r["subset"] == subset and r["split"] == "test"]
            assert abs(score["main_score"] - hf["score"]) < 1e-6
            ranking = "Retrieval" in task or "Reranking" in task
            assert score["main_score"] == score["ndcg_at_10" if ranking else "accuracy"]
            yield dict(board="MTEB", task=task, subset=subset, main_metric="NDCG@10" if ranking else "Accuracy",
                       main_score=score["main_score"], **metrics("MTEB", score if ranking else {}),
                       published_utc=date, version=data["mteb_version"], url=url)


if __name__ == "__main__":
    rows = [*image_scores(), *mteb_scores()]
    with Path("experiments/qv_bench.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
