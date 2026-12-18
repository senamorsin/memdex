"""Measure the same checkpoint on the same host, with and without dynamic quantization."""

import gc
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from src.embeddings import Encoder
from src.normalize import normalize
from src.retrieval import doc


class Size(io.RawIOBase):
    def __init__(self):
        self.n = 0

    def write(self, buf):
        n = len(buf)
        self.n += n
        return n


def run(name):
    encoder = Encoder(name)
    size = Size()
    torch.save(encoder.model.state_dict(), size)
    rows = pq.read_table("results/vlm/qwen3vl4_q4_balanced_cyr_small.parquet").to_pylist()
    texts = [normalize(doc(r, "desc")) for r in rows]
    queries = [
        normalize(q)
        for q in pq.read_table("data/queries.parquet", filters=[("split", "=", "dev")])[
            "query_text"
        ].to_pylist()
    ]
    encoder.encode(["разогрев"], True)
    timing = []
    for q in queries:
        t = time.perf_counter()
        encoder.encode([q], True)
        timing.append(1000 * (time.perf_counter() - t))
    t = time.perf_counter()
    mat = encoder.encode(texts)
    result = dict(
        name=name,
        state_bytes=size.n,
        linear_int8=getattr(encoder, "int8_layers", 0),
        p50_ms=float(np.median(timing)),
        p95_ms=float(np.percentile(timing, 95)),
        doc_ms=(time.perf_counter() - t) * 1000 / len(texts),
        threads=torch.get_num_threads(),
    )
    print(result, flush=True)
    return result, mat


if __name__ == "__main__":
    data = {}
    for name in ["bge8", "bgecpu"]:
        data[name], arr = run(name)
        if name == "bge8":
            first = arr
        else:
            data["mean_cosine"] = float((first * arr).sum(1).mean())
        gc.collect()
    Path("results/cpu_pair.json").write_text(json.dumps(data, indent=2))
