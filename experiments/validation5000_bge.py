"""Re-score the frozen top-20 with BGE, retaining the existing fusion profile."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.fusion import refine
from src.rerank import document

MODEL = Path("models/bge-reranker-v2-m3")
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
BEFORE = Path("results/validation5000/run/before.parquet")
QUERIES = Path("data/validation5000/final/queries.parquet")
DOCS = Path("data/full/indexed.parquet")
OUTPUT = Path("results/validation5000/bge")
MODEL_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"


class BGE:
    def __init__(self, batch=20):
        self.batch = batch
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                MODEL,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float16,
            )
            .to("cuda")
            .eval()
        )

    def score(self, query, docs):
        import torch

        logits = []
        with torch.inference_mode():
            for start in range(0, 20, self.batch):
                group = docs[start : start + self.batch]
                tokens = self.tokenizer(
                    [query] * len(group),
                    group,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to("cuda")
                logits.extend(
                    self.model(**tokens).logits.reshape(-1).float().cpu().tolist()
                )
        if len(logits) != 20 or not np.isfinite(logits).all():
            raise ValueError("Expected 20 finite model logits")
        return np.asarray(logits, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect files without loading a model or using GPU",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Score all 5,000 queries instead of the visually reviewed subset",
    )
    parser.add_argument(
        "--latency", action="store_true", help="Measure the fixed 50-query dev sample"
    )
    parser.add_argument("--batch", type=int, default=20, choices=[4, 20])
    args = parser.parse_args()
    before_path = BEFORE.with_name("latency.parquet") if args.latency else BEFORE
    files = (
        "config.json",
        "model.safetensors",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    missing = [str(MODEL / name) for name in files if not (MODEL / name).is_file()]
    missing += [str(p) for p in (before_path, QUERIES, DOCS) if not p.is_file()]
    if missing:
        print(
            json.dumps({"missing": missing, "revision": REVISION}, ensure_ascii=False)
        )
        return 2
    with (MODEL / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError("Model SHA256 does not match the pinned Hugging Face revision")
    queries = pq.read_table(QUERIES).to_pylist()
    queries = [q for q in queries if args.all or args.latency or q["visually_reviewed"]]
    query_map = {q["query_id"]: q for q in queries}
    if len(query_map) != len(queries):
        raise ValueError("Duplicate query IDs")
    before = [
        r for r in pq.read_table(before_path).to_pylist() if r["query_id"] in query_map
    ]
    if args.latency:
        if len(before) != 50 or any(
            query_map[r["query_id"]]["split"] != "dev" for r in before
        ):
            raise ValueError("Expected 50 dev queries in the fixed latency sample")
        query_map = {r["query_id"]: query_map[r["query_id"]] for r in before}
        queries = list(query_map.values())
    if len(before) != len(queries) or len({r["query_id"] for r in before}) != len(
        queries
    ):
        raise ValueError("Missing or repeated first-stage results")
    required = set()
    for row in before:
        if (
            len(row["before"]) != 100
            or len(row["scores"]) != 100
            or len(set(row["before"])) != 100
        ):
            raise ValueError("Expected 100 distinct IDs and 100 aligned scores")
        if not np.isfinite(np.asarray(row["scores"], dtype=np.float64)).all():
            raise ValueError("Non-finite first-stage scores")
        required.update(row["before"][:20])
    fields = ["id", "ocr_raw", "caption", "meaning", "use_cases", "tags"]
    docs = {
        r["id"]: document(r)
        for r in pq.read_table(DOCS, columns=fields).to_pylist()
        if r["id"] in required
    }
    if set(docs) != required:
        raise ValueError("Missing documents in full corpus")
    config = json.loads(Path("experiments/fusion_frozen.json").read_text())
    if (
        config["depth"],
        config["batch_size"],
        config["alpha"],
        config["keep_first"],
    ) != (20, 4, 0.25, True):
        raise ValueError("Frozen fusion profile has changed")
    summary = {
        "revision": REVISION,
        "queries": len(queries),
        "split": {s: sum(q["split"] == s for q in queries) for s in ("dev", "test")},
        "documents": len(docs),
        "depth": 20,
        "batch": args.batch,
        "max_length": 128,
        "alpha": 0.25,
        "keep_first": True,
        "device": "cuda",
        "dtype": "float16",
        "latency": args.latency,
        "model_sha256": MODEL_SHA256,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.dry_run:
        return 0

    import torch

    model = BGE(args.batch)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Checkpoints are bound to the exact input files and inference settings.
    digest = hashlib.sha256()
    for path in (
        before_path,
        QUERIES,
        Path("experiments/fusion_frozen.json"),
        Path(__file__),
    ):
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
    digest.update(json.dumps(summary, sort_keys=True).encode())
    checkpoint = OUTPUT / (digest.hexdigest() + ".jsonl")
    saved = {}
    if checkpoint.exists() and not args.latency:
        for line in checkpoint.read_text().splitlines():
            row = json.loads(line)
            saved[row["query_id"]] = row

    def score(query, ids):
        return model.score(query, [docs[i] for i in ids]).tolist()

    if args.latency:
        score(query_map[before[0]["query_id"]]["query_text"], before[0]["before"][:20])
        torch.cuda.synchronize()
    # Latency sampling starts fresh and never touches resumable ranking checkpoints.
    checkpoint = OUTPUT / "latency.tmp.jsonl" if args.latency else checkpoint
    with checkpoint.open("w" if args.latency else "a", encoding="utf-8") as partial:
        for row in before:
            qid = row["query_id"]
            if qid in saved:
                continue
            torch.cuda.synchronize()
            started = time.perf_counter()
            logits = score(query_map[qid]["query_text"], row["before"][:20])
            torch.cuda.synchronize()
            order = refine(
                np.asarray(row["scores"], dtype=np.float32),
                np.asarray(logits, dtype=np.float32),
                20,
                0.25,
                True,
            )
            elapsed = (time.perf_counter() - started) * 1000
            result = {
                "query_id": qid,
                "before": row["before"],
                "after": [row["before"][int(i)] for i in order] + row["before"][20:],
                "edge_ms": elapsed,
                "logits": logits,
            }
            partial.write(json.dumps(result, ensure_ascii=False) + "\n")
            partial.flush()
            saved[qid] = result
            if len(saved) % 25 == 0:
                print("processed", len(saved), "of", len(before), flush=True)
    result = [saved[r["query_id"]] for r in before]
    name = "latency" if args.latency else "ranks"
    tmp = OUTPUT / (name + ".tmp.parquet")
    pq.write_table(pa.Table.from_pylist(result), tmp, compression="zstd")
    tmp.replace(OUTPUT / (name + ".parquet"))
    summary["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (OUTPUT / ("latency.json" if args.latency else "config.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
