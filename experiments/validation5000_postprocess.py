"""Latency of new UI response and post-moderation recall on unchanged 5k pools."""

import json

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_compare import MODELS, export
from experiments.validation5000_metrics import DATA, RUN, load_rows, values
from src.fusion import refine


def main():
    keys = load_rows(DATA / "queries.parquet", "query_id")
    samples = load_rows(RUN / "latency.parquet", "query_id")
    assert len(samples) == 50 and all(keys[k]["split"] == "dev" for k in samples)
    pool = load_rows(RUN / "before.parquet", "query_id")
    allowed = {
        r["id"]
        for r in pq.read_table(
            "data/full/facets.parquet", columns=["id", "visible"]
        ).to_pylist()
        if r["visible"]
    }
    selected = json.loads((RUN / "selected.json").read_text())
    times = []
    filtered = []
    for name in ("none", *MODELS):
        sampled = load_rows(RUN / f"timing-{name}.parquet", "query_id")
        if samples.keys() != sampled.keys():
            raise ValueError(f"{name} sample mismatch")
        if name == "none":
            rows = {k: {**v, "after": v["before"]} for k, v in pool.items()}
        else:
            folder = RUN if name == "edge" else RUN.parent / name
            rows = load_rows(folder / "ranks.parquet", "query_id")
        time = {"model": name, "n": len(sampled)}
        for ms in ("encode_ms", "retrieve_ms", "rerank_ms", "finish_ms", "ready_ms"):
            arr = np.array([r[ms] for r in sampled.values()])
            assert np.isfinite(arr).all() and (arr >= 0).all()
            time[ms] = float(arr.mean())
            time[ms + "_p50"] = float(np.median(arr))
            time[ms + "_p95"] = float(np.quantile(arr, 0.95))
        time["same_pool"] = sum(
            sampled[k]["before"] == pool[k]["before"] for k in samples
        )
        time["same_first_page"] = sum(
            sampled[k]["after"][:12] == rows[k]["after"][:12] for k in samples
        )
        time["mean_returned"] = np.mean([r["returned"] for r in sampled.values()])
        times.append(time)
        for stage in ("fixed", "selected"):
            eligible = []
            test = []
            reviewed = []
            for key, query in keys.items():
                if query["split"] != "test":
                    continue
                target = query["target_meme_id"]
                row = rows[key]
                if stage == "fixed" or name == "none":
                    full = row["after"]
                else:
                    spec = selected[name]
                    order = refine(
                        np.array(pool[key]["scores"], np.float32),
                        np.array(row["logits"], np.float32),
                        20,
                        spec["alpha"],
                        spec["keep_first"],
                    )
                    full = [row["before"][i] for i in order] + row["before"][20:]
                visible = [k for k in full if k in allowed]
                pos = visible.index(target) + 1 if target in visible else 101
                test.append(pos)
                if target in allowed:
                    eligible.append(pos)
                    if query["visually_reviewed"]:
                        reviewed.append(pos)
            for group, p in (
                ("test", test),
                ("test_eligible", eligible),
                ("test_eligible_reviewed", reviewed),
            ):
                filtered.append(
                    {
                        "stage": stage,
                        "group": group,
                        "model": name,
                        "n": len(p),
                        **values(p),
                    }
                )
    export(RUN / "moderated.csv", filtered)
    export(RUN / "timings.csv", times)
    print(
        "order matches on warmed queries",
        [(r["model"], r["same_pool"], r["same_first_page"]) for r in times],
    )


if __name__ == "__main__":
    main()
