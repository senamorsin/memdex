"""Warm HTTP latency, interleaved methods and identical dev queries. No full-catalog relevance assumption."""

import csv
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq


def bench(url="http://127.0.0.1:8731", n=80):
    client = httpx.Client(base_url=url, timeout=60, trust_env=False)
    info = client.get("/api/info").raise_for_status().json()
    root = Path("results") / info["scope"]
    root.mkdir(exist_ok=True, parents=True)
    modes = ["bm25", "rrf", "ocr", "desc", "auto"]
    if info.get("rerank"):
        modes.append("rerank")
    rng = np.random.default_rng(42)
    queries = pq.read_table("data/queries.parquet", filters=[("split", "=", "dev")]).to_pylist()
    rng.shuffle(queries)
    qs = queries[:n]
    samples = []
    for i, q in enumerate([queries[-1]] + qs):
        for mode in rng.permutation(modes):
            t = time.perf_counter()
            res = client.get(
                "/api/search", params=dict(q=q["query_text"], mode=mode, k=10)
            ).raise_for_status()
            elapsed = (time.perf_counter() - t) * 1000
            obj = res.json()
            ids = [r["id"] for r in obj["items"]]
            assert len(ids) == len(set(ids)) <= 10
            if mode not in ("bm25",):
                assert len(ids) == 10
            if i:
                samples.append(
                    dict(
                        mode=mode,
                        query_id=q["query_id"],
                        http_ms=elapsed,
                        engine_ms=obj["ms"],
                        ids=ids,
                    )
                )
            elif ids:
                img = client.get(obj["items"][0]["image"]).raise_for_status()
                assert img.headers["content-type"].startswith("image/")
    startup = {}
    for method in ("vision", "mistral"):
        if not info.get(method):
            continue
        modes.append(method)
        # A different encoder is loaded once. Keep its cold start separate from the warm distribution.
        for i, q in enumerate([queries[-1]] + qs):
            t = time.perf_counter()
            obj = (
                client.get("/api/search", params=dict(q=q["query_text"], mode=method, k=10))
                .raise_for_status()
                .json()
            )
            elapsed = (time.perf_counter() - t) * 1000
            ids = [r["id"] for r in obj["items"]]
            assert len(ids) == len(set(ids)) == 10
            if i:
                samples.append(
                    dict(
                        mode=method,
                        query_id=q["query_id"],
                        http_ms=elapsed,
                        engine_ms=obj["ms"],
                        ids=ids,
                    )
                )
            else:
                startup[method + "_ms"] = elapsed
                client.get(obj["items"][0]["image"]).raise_for_status()
        t = time.perf_counter()
        client.get("/api/search", params=dict(q="кот", mode="auto", k=10)).raise_for_status()
        startup[method + "_to_auto_ms"] = (time.perf_counter() - t) * 1000
        (root / "api_switch.json").write_text(json.dumps(startup))
    assert client.get("/image/unknown").status_code == 404
    assert client.get("/api/search", params=dict(q=" ")).status_code == 422
    assert client.get("/api/search", params=dict(q="кот", k=300)).status_code == 422
    (root / "api_samples.json").write_text(json.dumps(samples, ensure_ascii=False))
    result = []
    for mode in modes:
        rec = dict(
            mode=mode,
            n=len(qs),
            size=info["count"],
            model={"vision": "qv", "mistral": "mistral"}.get(mode, info["model"]),
        )
        for key in ("engine_ms", "http_ms"):
            t = [a[key] for a in samples if a["mode"] == mode]
            for p in (50, 95, 99):
                rec[f"{key}_p{p}"] = np.percentile(t, p)
        result.append(rec)
        print(mode, round(rec["http_ms_p50"], 2), round(rec["http_ms_p95"], 2))
    with open(root / "api_latency.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    client.close()


if __name__ == "__main__":
    bench(*sys.argv[1:])
