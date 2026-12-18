"""Write production data without ever reading queries, gold transcripts, or qrels."""

import argparse
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.embeddings import Encoder, vectors
from src.normalize import normalize
from src.profiles import full_ocr
from src.retrieval import Lexical, doc


def by_id(file):
    rows = pq.read_table(file).to_pylist()
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows)
    return result


def write_index(scope, ocr, vlm, model, method, preview=False):
    base = Path("data") if scope == "validation" else Path("data/full")
    manifest = base / ("partial.parquet" if preview else "memes.parquet")
    raw = by_id(manifest)
    started = time.perf_counter()
    results = Path("results")
    is_full = scope == "full"
    recognized = by_id(full_ocr(ocr) if is_full else results / "ocr" / f"{ocr}.parquet")
    annotations = (
        by_id(results / ("full/vlm" if is_full else "vlm") / f"{vlm}.parquet") if vlm else {}
    )
    rec_keys = [
        "ocr_raw",
        "ocr_blocks",
        "ocr_confidence",
        "ocr_status",
        "ocr_ms",
        "ocr_error",
        "ocr_variant",
    ]
    vlm_keys = [
        "caption",
        "meaning",
        "use_cases",
        "mood",
        "topics",
        "audience",
        "tags",
        "safety_labels",
        "synthetic_queries",
        "vlm_status",
        "vlm_ms",
    ]
    rows = []
    for id, r in raw.items():
        if preview and id not in recognized:
            continue
        for field in list(r):
            if field.startswith(
                ("ocr_embedding_", "desc_embedding_", "caption_embedding_", "meaning_embedding_")
            ):
                r.pop(field)
        r.update({k: recognized[id].get(k) for k in rec_keys})
        r["ocr_normalized"] = normalize(r["ocr_raw"]) if r["ocr_raw"] is not None else None
        r.update({k: annotations.get(id, {}).get(k) for k in vlm_keys})
        if vlm and not preview:
            assert id in annotations, id
        rows.append(r)
    idx = Path("artifacts/indexes") / scope
    idx.mkdir(parents=True, exist_ok=True)
    embed = Path("artifacts/embeddings") / scope / model
    enc = Encoder(model)
    times = {}
    matrices = {}
    table = pa.Table.from_pylist(rows)
    for name in ["ocr", "desc", "caption", "meaning"]:
        t = time.perf_counter()
        items = [(r["id"], doc(r, name)) for r in rows]
        field = name + "_embedding"
        if any(s.strip() for _, s in items):
            if name in ("ocr", "desc"):
                Lexical(items, "lemma").save(idx / name)
            ids, mat = vectors(enc, [(id, normalize(s)) for id, s in items], embed / name)
            matrices[name] = (ids, mat)
            lookup = dict(zip(ids, range(len(ids))))
            if mat.shape[1] != 1024:
                # The canonical 1024-D slot stays null for a compact encoder.
                table = replace(table, field, pa.nulls(len(rows), pa.list_(pa.float32())))
                field += "_" + model
            array = pa.FixedSizeListArray.from_arrays(pa.array(mat.ravel()), mat.shape[1])
            col = array.take(pa.array([lookup.get(r["id"]) for r in rows], type=pa.int64()))
            # Variable-list physical storage avoids nullable fixed-list Parquet bugs.
            table = replace(table, field, col.cast(pa.list_(pa.float32())))
        else:
            table = replace(table, field, pa.nulls(len(rows), pa.list_(pa.float32())))
        times[name] = time.perf_counter() - t
    if "clip_embedding" not in table.column_names:
        table = table.append_column("clip_embedding", pa.nulls(len(rows), pa.list_(pa.float32())))
    target = base / ("indexed.parquet" if is_full else "memes.parquet")
    pq.write_table(table, target.with_suffix(".tmp"), compression="zstd")
    target.with_suffix(".tmp").replace(target)
    meta = dict(
        scope=scope,
        model=model,
        method=method,
        vlm=vlm,
        ocr=ocr,
        count=len(rows),
        times_s=times,
        elapsed_s=time.perf_counter() - started,
        fields=list(matrices),
        file=str(target),
        vectors=str(embed),
    )
    (idx / "meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)


def replace(table, name, col):
    if name in table.column_names:
        return table.set_column(table.column_names.index(name), name, col)
    return table.append_column(name, col)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["validation", "full"])
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    conf = json.loads(Path("experiments/frozen.json").read_text())["production"]
    write_index(args.scope, **conf, preview=args.preview)
