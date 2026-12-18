"""Populate the team's 1024-D interface if the winning encoder is a different size.

Execute this module after src.index exits. These compatibility vectors never
participate in the selected system's retrieval, ranking or timing.
"""

import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.embeddings import Encoder, vectors
from src.index import replace
from src.normalize import normalize
from src.retrieval import doc


def build(scope):
    meta_path = Path("artifacts/indexes") / scope / "meta.json"
    meta = json.loads(meta_path.read_text())
    source = Path(meta["vectors"])
    dim = np.load(source / "ocr/vectors.npy", mmap_mode="r").shape[1]
    if dim == 1024:
        return
    t = time.perf_counter()
    compatibility = source.parent / "bge"
    path = Path(meta["file"])
    table = pq.read_table(path)
    rows = table.select(["id", "ocr_raw", "caption", "meaning", "use_cases", "tags"]).to_pylist()
    enc = Encoder("bge")
    for key in meta["fields"]:
        items = [(r["id"], normalize(doc(r, key))) for r in rows]
        ids, mat = vectors(enc, items, compatibility / key)
        assert mat.shape[1] == 1024
        assert ids == json.loads((source / key / "ids.json").read_text())
        lookup = dict(zip(ids, range(len(ids))))
        array = pa.FixedSizeListArray.from_arrays(pa.array(mat.ravel()), 1024)
        col = array.take(pa.array([lookup.get(r["id"]) for r in rows], type=pa.int64()))
        table = replace(table, key + "_embedding", col.cast(pa.list_(pa.float32())))
    pq.write_table(table, path.with_suffix(".tmp"), compression="zstd")
    path.with_suffix(".tmp").replace(path)
    meta["canonical"] = dict(
        model="bge", vectors=str(compatibility), elapsed_s=time.perf_counter() - t
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    print(meta["canonical"])


if __name__ == "__main__":
    build(sys.argv[1])
