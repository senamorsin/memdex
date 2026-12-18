"""Small, isolated GPU reranking test on saved dev inputs. No HTTP or API logs."""

import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_bge import BGE, MODEL, MODEL_SHA256, REVISION
from experiments.validation5000_metrics import DATA, RUN
from src.fusion import refine
from src.rerank import document


def workload(n=64):
    visible = {
        r["id"]
        for r in pq.read_table(
            "data/full/facets.parquet", columns=["id", "visible"]
        ).to_pylist()
        if r["visible"]
    }
    queries = {
        r["query_id"]: r["query_text"]
        for r in pq.read_table(
            DATA / "queries.parquet", filters=[("split", "=", "dev")]
        ).to_pylist()
    }
    rows = [
        r
        for r in pq.read_table(RUN / "before.parquet").to_pylist()
        if r["query_id"] in queries
    ]
    rows = random.Random(1428).sample(rows, n)
    fields = ["id", "ocr_raw", "caption", "meaning", "use_cases", "tags"]
    docs = {
        r["id"]: document(r)
        for r in pq.read_table("data/full/indexed.parquet", columns=fields).to_pylist()
        if r["id"] in visible
    }
    result = []
    for r in rows:
        positions = [i for i, ident in enumerate(r["before"]) if ident in visible][:20]
        assert len(positions) == 20
        result.append(
            (
                queries[r["query_id"]],
                [docs[r["before"][i]] for i in positions],
                np.array(r["scores"], np.float32)[positions],
            )
        )
    return result


def main():
    import torch

    with (MODEL / "model.safetensors").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == MODEL_SHA256
    jobs = workload()
    free, total = torch.cuda.mem_get_info()
    if free < 1860 * 1024**2:
        raise RuntimeError("Insufficient spare VRAM")
    # Keep substantial headroom for the live service on the same laptop.
    torch.cuda.set_per_process_memory_fraction(
        min(1580 * 1024**2, free - 520 * 1024**2) / total
    )
    scorer = BGE()
    results = []
    initial = None

    def infer(batch):
        queries = [q for q, docs, _ in batch for _ in docs]
        passages = [d for _, docs, _ in batch for d in docs]
        tokens = scorer.tokenizer(
            queries,
            passages,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to("cuda")
        logits = scorer.model(**tokens).logits.reshape(-1, 20).float().cpu().numpy()
        assert np.isfinite(logits).all()
        return refine(np.stack([z for _, _, z in batch]), logits, 20, 0.75, False)

    with torch.inference_mode():
        for size in (1, 2, 4, 4, 2, 1):
            try:
                torch.cuda.reset_peak_memory_stats()
                for _ in range(3):
                    infer(jobs[:size])
                history = []
                orders = []
                for start in range(0, len(jobs), size):
                    batch = jobs[start : start + size]
                    tic = perf_counter()
                    order = infer(batch)
                    history.append((perf_counter() - tic) * 1000)
                    orders.extend(order.tolist())
                if initial is None:
                    initial = orders
                result = {
                    "queries_per_batch": size,
                    "documents_per_query": 20,
                    "batches": len(history),
                    "ms_per_batch_mean": float(np.mean(history)),
                    "ms_per_batch_p50": float(np.median(history)),
                    "ms_per_batch_p95": float(np.quantile(history, 0.95)),
                    "stage_qps": len(jobs) * 1000 / sum(history),
                    "top1_matches": sum(
                        a[0] == b[0] for a, b in zip(initial, orders, strict=True)
                    ),
                    "first12_order_matches": sum(
                        a[:12] == b[:12] for a, b in zip(initial, orders, strict=True)
                    ),
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                }
                print(result, flush=True)
                results.append(result)
            except torch.cuda.OutOfMemoryError:
                print("Memory budget reached", size, flush=True)
                break
    output = Path("results/planning/bge_capacity.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        json.dumps(
            {
                "revision": REVISION,
                "seed": 1428,
                "n_dev": len(jobs),
                "scope": "reranker only, FP16, 20 visible candidates, 128 tokens per pair, no queue or query encoders",
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
