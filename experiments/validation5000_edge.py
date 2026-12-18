"""Replay the service's CPU reranker with fixed INT8 batches on each saved block."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.validation5000_live import BLOCK, DATA, OUT, fingerprint, save
from src.fusion import refine
from src.rerank import Reranker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if (OUT / "signature.txt").read_text().strip() != fingerprint():
        raise ValueError("Retrieval signature mismatch")
    cfg = json.loads((OUT / "profile.json").read_text())
    queries = {
        r["query_id"]: r["query_text"]
        for r in pq.read_table(DATA / "queries.parquet").to_pylist()
    }
    ids = set(json.loads((OUT / "ids.json").read_text()))
    fields = ["id", "ocr_raw", "caption", "meaning", "use_cases", "tags"]
    docs = {
        r["id"]: r
        for r in pq.read_table("data/full/indexed.parquet", columns=fields).to_pylist()
        if r["id"] in ids
    }
    assert ids == docs.keys() and len(ids) == len(queries) == 5000
    model = Reranker(threads=args.threads)
    depth, b = cfg["depth"], cfg["batch_size"]
    assert depth == 20 and b == 4 and cfg["keep_first"]

    def rerank(row):
        start = time.perf_counter()
        qid, before = row["query_id"], row["before"]
        logits = np.concatenate(
            [
                model.score(queries[qid], before[i : i + b], docs)
                for i in range(0, depth, b)
            ]
        )
        scores = np.asarray(row["scores"], dtype=np.float32)
        order = refine(scores, logits, depth, cfg["alpha"], cfg["keep_first"])
        after = [before[i] for i in order] + before[depth:]
        return {
            "query_id": qid,
            "before": before,
            "after": after,
            "logits": logits.tolist(),
            "edge_ms": (time.perf_counter() - start) * 1000,
        }

    sample = pq.read_table(OUT / "latency.parquet").to_pylist()
    start = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        replay = list(pool.map(rerank, sample))
        matches = sum(
            x["after"] == y["after"] for x, y in zip(sample, replay, strict=True)
        )
        print(
            f"Server order reproduced on {matches}/{len(sample)} queries in {time.perf_counter() - start:.1f} s",
            flush=True,
        )
        if matches != len(sample):
            raise RuntimeError(
                "CPU scoring mismatch. Retry with --threads 4 --workers 2"
            )
        blocks = []
        start = time.perf_counter()
        for offset in range(0, len(queries), BLOCK):
            path = OUT / f"pool-{offset:04d}.parquet"
            output = OUT / f"edge-{offset:04d}.parquet"
            wait_start = time.monotonic()
            while not path.exists():
                if time.monotonic() - wait_start > 300:
                    raise RuntimeError(f"No data for {offset} for 300 seconds")
                time.sleep(2)
            batch = pq.read_table(path).to_pylist()
            if not output.exists():
                save(output, list(pool.map(rerank, batch)))
            block = pq.read_table(output)
            assert block["query_id"].to_pylist() == [r["query_id"] for r in batch]
            blocks.append(block)
            print(
                f"{offset + len(batch)}/{len(queries)} in {time.perf_counter() - start:.2f} s",
                flush=True,
            )
        tmp = OUT / "ranks.tmp"
        pq.write_table(pa.concat_tables(blocks), tmp, compression="zstd")
        tmp.replace(OUT / "ranks.parquet")


if __name__ == "__main__":
    main()
