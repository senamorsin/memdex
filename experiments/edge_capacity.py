"""CPU-only closed-loop Edge capacity on fixed dev candidates, without server calls."""

import argparse
import csv
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Set before numpy, tokenizers and onnxruntime are imported.
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
    CUDA_VISIBLE_DEVICES="",
)

import numpy as np
import pyarrow.parquet as pq

from src.fusion import refine
from src.rerank import Reranker

DATA = Path("data/validation5000/final")
RUN = Path("results/validation5000/run")
OUT = Path("results/planning")
CONFIGS = ((1, 4), (4, 1), (4, 2), (2, 4))


def physical_cpus(limit=8):
    permitted = os.sched_getaffinity(0)
    selected, cores = [], set()
    for cpu in sorted(permitted):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        core = (
            (base / "physical_package_id").read_text().strip(),
            (base / "core_id").read_text().strip(),
        )
        if core not in cores:
            selected.append(cpu)
            cores.add(core)
            if len(selected) == limit:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    if args.seconds <= 0 or args.samples <= 0:
        parser.error("seconds and samples must be positive")
    cpus = physical_cpus()
    os.sched_setaffinity(0, cpus)
    os.nice(5)
    profile = json.loads((RUN / "profile.json").read_text())
    if (
        profile["depth"],
        profile["batch_size"],
        profile["alpha"],
        profile["keep_first"],
    ) != (20, 4, 0.25, True):
        raise ValueError("Different ranking profile")
    qs = {
        r["query_id"]: r["query_text"]
        for r in pq.read_table(
            DATA / "queries.parquet", filters=[("split", "=", "dev")]
        ).to_pylist()
    }
    candidates = [
        r
        for r in pq.read_table(RUN / "before.parquet").to_pylist()
        if r["query_id"] in qs
    ]
    selected = random.Random(7195).sample(
        candidates, min(args.samples, len(candidates))
    )
    expected = {
        r["query_id"]: r["after"]
        for r in pq.read_table(
            RUN / "ranks.parquet", columns=["query_id", "after"]
        ).to_pylist()
    }
    needed = {key for row in selected for key in row["before"][:20]}
    docs = {
        r["id"]: r
        for r in pq.read_table(
            "data/full/indexed.parquet",
            columns=["id", "ocr_raw", "caption", "meaning", "use_cases", "tags"],
        ).to_pylist()
        if r["id"] in needed
    }
    if set(docs) != needed:
        raise ValueError("Missing candidate documents")
    summary = []
    reference = {}
    for workers, threads in CONFIGS:
        model = Reranker(threads=threads)

        def process(row, model=model):
            before = row["before"]
            logits = np.concatenate(
                [
                    model.score(qs[row["query_id"]], before[i : i + 4], docs)
                    for i in range(0, 20, 4)
                ]
            )
            order = refine(
                np.asarray(row["scores"], np.float32), logits, 20, 0.25, True
            )
            return [before[j] for j in order] + before[20:], logits

        # All samples are warmed and checked against the original frozen run, without timing.
        for row in selected:
            after, logits = process(row)
            if workers == 1:
                reference[row["query_id"]] = (after, logits)
            if (
                after != expected[row["query_id"]]
                or after != reference[row["query_id"]][0]
                or not np.allclose(
                    logits, reference[row["query_id"]][1], atol=1e-5, rtol=1e-5
                )
            ):
                raise RuntimeError(
                    f"Parity mismatch in {workers}x{threads}, query {row['query_id']}"
                )

        def worker(n, deadline):
            times = []
            differences = 0
            i = n
            while time.perf_counter() < deadline:
                row = selected[i % len(selected)]
                start = time.perf_counter()
                after, _ = process(row)
                times.append(1000 * (time.perf_counter() - start))
                differences += after != reference[row["query_id"]][0]
                i += workers
            return times, differences

        with ThreadPoolExecutor(workers) as pool:
            start = time.perf_counter()
            deadline = start + args.seconds
            results = list(pool.map(lambda i: worker(i, deadline), range(workers)))
            elapsed = time.perf_counter() - start
        latencies = [ms for batch, _ in results for ms in batch]
        count = len(latencies)
        mismatch = sum(d for _, d in results)
        result = dict(
            workers=workers,
            ort_threads=threads,
            shared_session=True,
            requests=count,
            elapsed_s=round(elapsed, 3),
            qps=round(count / elapsed, 3),
            p50_ms=round(float(np.percentile(latencies, 50)), 2),
            p95_ms=round(float(np.percentile(latencies, 95)), 2),
            parity_checked=len(selected) + count,
            parity_mismatches=mismatch,
        )
        summary.append(result)
        print(json.dumps(result), flush=True)
        del model
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "description": "Edge only, closed-loop saturated workers; not end-to-end search",
        "dataset": "dev fixed candidates, 20 documents in 5 batches of 4",
        "seed": 7195,
        "samples": len(selected),
        "duration_target_s": args.seconds,
        "cpu_affinity": cpus,
        "ort_provider": "CPUExecutionProvider",
        "comparison": "original saved ranks and 1x4 sequential rerank",
        "limitations": "Shared hardware, model already loaded, excludes queue, embedding, retrieval and network.",
        "configs": summary,
    }
    (OUT / "edge_capacity.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    with (OUT / "edge_capacity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
