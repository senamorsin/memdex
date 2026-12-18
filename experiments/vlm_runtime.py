"""Summarize timings and optional first-batch replay. No references or queries."""

import csv
import json
from pathlib import Path
from statistics import mean, median

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/vlm"


def compare_replay(variant):
    """Compare two first batches after checking both configuration and per-ID input."""
    roots = [RUNS, RUNS / "repeat20"]
    configs = [json.loads((root / f"{variant}.config.json").read_text()) for root in roots]
    if configs[0] != configs[1]:
        raise ValueError(f"{variant}: settings changed")
    batches = [
        json.loads((root / f"{variant}_batches/00000000.json").read_text()) for root in roots
    ]
    inputs = [[(r["id"], r["sha256_input"]) for r in rows] for rows in batches]
    if inputs[0] != inputs[1] or len(inputs[0]) != 20:
        raise ValueError(f"{variant}: inputs changed")
    result = {"variant": variant, "same_inputs": len(inputs[0])}
    for name, rows in zip(("first", "repeat"), batches):
        result[name] = {
            "ok": sum(r["vlm_status"] == "ok" for r in rows),
            "retries": sum(r["attempts"] - 1 for r in rows),
            "seconds": round(sum(r["vlm_ms"] for r in rows) / 1000, 3),
        }
    result["exact_matches"] = {
        k: sum(a.get(k) is not None and a[k] == b.get(k) for a, b in zip(*batches))
        for k in ("caption", "meaning", "synthetic_queries")
    }
    return result


def records():
    for path in sorted(RUNS.glob("*balanced*.parquet")):
        rows = pq.read_table(
            path,
            columns=[
                "id",
                "vlm_ms",
                "vlm_latency_ms",
                "tokens",
                "prompt_tokens",
                "vlm_status",
                "attempts",
            ],
        ).to_pylist()
        if len(rows) != 100:
            continue
        assert len({r["id"] for r in rows}) == len(rows)
        config = json.loads(path.with_suffix(".config.json").read_text())
        stats = json.loads(path.with_suffix(".stats.json").read_text())
        assert stats["n"] == 100
        batch_size = config["parallel"]
        if batch_size != 20:
            raise ValueError(f"{path}: compare with the same batch size")
        ocr = pq.read_table(ROOT / config["ocr"], columns=["id", "ocr_ms"]).to_pylist()
        timing = {r["id"]: r["ocr_ms"] for r in ocr}
        all_ms = mean(r["vlm_ms"] for r in rows)
        ocr_ms = mean(timing[r["id"]] for r in rows)
        # Exclude first 20 examples equally for all balanced configurations.
        warm_ms = mean(r["vlm_ms"] for r in rows[batch_size:])
        successes = [r for r in rows if r["vlm_status"] == "ok"]
        yield {
            "variant": path.stem,
            "ok": len(successes),
            "n": len(rows),
            "retries": sum(r["attempts"] - 1 for r in rows),
            "tokens_input_mean": mean(r["prompt_tokens"] for r in successes),
            "tokens_final_mean": mean(r["tokens"] for r in successes),
            "first_20_s": sum(r["vlm_ms"] for r in rows[:batch_size]) / 1000,
            "vlm_total_s": sum(r["vlm_ms"] for r in rows) / 1000,
            "vlm_all_ms": all_ms,
            "vlm_last_80_ms": warm_ms,
            "single_job_median_ms": median(r["vlm_latency_ms"] for r in rows),
            "single_job_p95_ms": stats["p95_latency_ms"],
            "ocr_ms": ocr_ms,
            "estimated_serial_ms": all_ms + ocr_ms,
            "projected_vlm_last80_30000_h": warm_ms * 30000 / 3600000,
        }


if __name__ == "__main__":
    data = list(records())
    with (RUNS / "runtime.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=data[0].keys())
        writer.writeheader()
        for row in data:
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    for path in (RUNS / "repeat20").glob("*balanced*.parquet"):
        result = compare_replay(path.stem)
        path.with_suffix(".comparison.json").write_text(json.dumps(result, indent=2) + "\n")
