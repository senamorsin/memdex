"""Estimate queueing and bytes using saved warm request traces, no live traffic."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_metrics import DATA, RUN

OUT = Path("results/planning")
SEED = 30042
N = 300


def fcfs(arrivals, service):
    """Finishing minus arrival time for a single work-conserving FIFO worker."""
    cumulative = np.cumsum(service)
    prior = np.r_[0.0, cumulative[:-1]]
    start_adjust = np.maximum.accumulate(arrivals - prior)
    return cumulative + start_adjust - arrivals


def estimate(costs):
    rng = np.random.default_rng(SEED)
    burst = rng.choice(costs, (2000, N)).cumsum(1)
    qps = 1 / costs.mean()
    rates = []
    for seconds in (180, 120, 60, 30, 10):
        rate = N / seconds
        rho = rate / qps
        result = {
            "seconds_per_person": seconds,
            "demand_rps": rate,
            "rho": rho,
            "excess_requests_per_minute": max(0.0, rate - qps) * 60,
        }
        if rho < 1:
            times = []
            for _ in range(50):
                arrivals = np.cumsum(rng.exponential(1 / rate, 5000))
                waits = fcfs(arrivals, rng.choice(costs, len(arrivals)))
                times.extend(waits[1000:])
            result.update(
                p50_s=float(np.median(times)), p95_s=float(np.quantile(times, 0.95))
            )
        rates.append(result)
    return {
        "trace_n": len(costs),
        "mean_ms": float(costs.mean() * 1000),
        "capacity_qps": float(qps),
        "mean_burst_median_s": float(np.median(burst, axis=1).mean()),
        "mean_burst_p95_s": float(np.quantile(burst, 0.95, axis=1).mean()),
        "mean_burst_last_s": float(burst[:, -1].mean()),
        "rates": rates,
    }


def main():
    allowed = {
        r["id"]
        for r in pq.read_table(
            "data/full/facets.parquet", columns=["id", "visible"]
        ).to_pylist()
        if r["visible"]
    }
    paths = {
        r["id"]: Path(r["image_path"])
        for r in pq.read_table(
            DATA / "memes.parquet", columns=["id", "image_path"]
        ).to_pylist()
        if r["id"] in allowed
    }
    dev = set(
        pq.read_table(
            DATA / "queries.parquet",
            columns=["query_id"],
            filters=[("split", "=", "dev")],
        )["query_id"].to_pylist()
    )
    output = {
        "people": N,
        "seed": SEED,
        "assumptions": [
            "one FIFO worker, warm 5k benchmark, 50 recorded requests",
            "Poisson arrivals, no cache, no timeouts, 50 x 5000 arrivals, 1000 discarded per run",
            "2000 simulated simultaneous bursts, uniform resampling of saved times",
            "no network, request logging, HTTP, image transfer or full-corpus timing included",
        ],
        "profiles": {},
    }
    for model in ("edge", "bge", "chopper", "jina", "none"):
        rows = pq.read_table(RUN / f"timing-{model}.parquet").to_pylist()
        assert len(rows) == len({r["query_id"] for r in rows}) == 50 and all(
            r["query_id"] in dev for r in rows
        )
        output["profiles"][model] = estimate(
            np.asarray([r["ready_ms"] * 0.001 for r in rows])
        )
        if model == "edge":
            candidates = [[k for k in r["after"] if k in allowed][:12] for r in rows]
            assert min(map(len, candidates)) == 12
            traffic = np.array(
                [sum(paths[k].stat().st_size for k in page) for page in candidates]
            )
            output["page_images"] = {
                "n": len(traffic),
                "images": 12,
                "assumptions": "Original files on disk if all 12 are fetched once, no HTTP overhead or JSON, decimal MB.",
                "mean_MB": float(np.mean(traffic) / 1e6),
                "median_MB": float(np.median(traffic) / 1e6),
                "p95_MB": float(np.quantile(traffic, 0.95) / 1e6),
                "mean_300_MB": float(N * np.mean(traffic) / 1e6),
                "Mbit_per_second_at_5rps": float(5 * 8 * np.mean(traffic) / 1e6),
            }
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "capacity.json").write_text(json.dumps(output, indent=2) + "\n")
    for model, v in output["profiles"].items():
        print(
            model,
            round(v["capacity_qps"], 2),
            round(v["mean_burst_p95_s"], 2),
            round(v["mean_burst_last_s"], 2),
            [round(x["p95_s"], 2) if "p95_s" in x else "-" for x in v["rates"]],
        )
    print(output["page_images"])


if __name__ == "__main__":
    main()
