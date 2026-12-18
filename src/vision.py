"""Direct text-to-image retrieval, separate from the caption grid."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import argparse, hashlib, json, time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.embeddings import Encoder
from src.evaluate import grades_metrics, save_csv
from src.normalize import normalize
from src.profiles import CYR, full_ocr
from src.retrieval import dense, join_matrix

clock = time.perf_counter
SIDES = [384, 512, 768]


@dataclass(frozen=True)
class Visual:
    name: str
    folder: str
    adapter: str
    modes: tuple
    sides: tuple
    dimensions: tuple

    @property
    def lock(self):
        return Path("experiments") / (self.folder + "_frozen.json")

    @property
    def out(self):
        return Path("results") / self.folder

    def storage(self, scope):
        return Path("artifacts/embeddings") / self.folder / scope

    def method(self, side, mode, dim):
        prefix = "visual" if self.name == "qv" else self.name
        return f"{prefix}-{mode}-{side}-{dim}"


QWEN = Visual(
    "qv", "vision", "qwen_embed", ("image", "joint", "mix20", "mix40"), tuple(SIDES), (1024, 2048)
)
MISTRAL = Visual("mistral", "mistral", "mistral_mm", ("image", "mix20", "mix40"), (448,), (1024,))
PROFILES = (QWEN, MISTRAL)


def unit(vec, dim):
    v = np.ascontiguousarray(vec[..., :dim], dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-12)


def inputs(full=False):
    path = "data/full/memes.parquet" if full else "data/memes.parquet"
    table = pq.read_table(path, columns=["id", "image_path", "sha256"]).to_pylist()
    ocr = full_ocr(CYR) if full else Path("results/ocr") / (CYR + ".parquet")
    rec = {x["id"]: x for x in pq.read_table(ocr, columns=["id", "ocr_raw", "ocr_ms"]).to_pylist()}
    assert len(set(r["id"] for r in table)) == len(table)
    return [
        dict(row, text=rec[row["id"]]["ocr_raw"] or "", ocr_ms=rec[row["id"]]["ocr_ms"])
        for row in table
    ]


def build(enc, rows, kind, side, root, refresh=False, readonly=False, spec=QWEN):
    root = root / kind / str(side)
    root.mkdir(exist_ok=True, parents=True)
    total = 0.0
    ids = []
    mats = []
    selected = [r for r in rows if kind != "ocr" or r["text"].strip()]
    for i in range(0, len(selected), 64):
        block = selected[i : i + 64]
        tag = hashlib.sha256(
            json.dumps(
                [
                    kind,
                    side,
                    [(r["id"], r["sha256"], r["text"] if kind != "image" else None) for r in block],
                ]
            ).encode()
        )
        tag.update((Path("src") / (spec.adapter + ".py")).read_bytes())
        key = root / (tag.hexdigest() + ".npz")
        if not key.exists() or refresh:
            if readonly:
                raise ValueError("Different validation image inputs after freeze")
            t = clock()
            if kind == "ocr":
                mat = enc.encode([normalize(r["text"]) for r in block], batch=8)
            elif spec == MISTRAL:
                mat = enc.encode_images([r["image_path"] for r in block], batch=4)
            else:
                texts = [r["text"][:360] for r in block] if kind == "joint" else None
                mat = enc.encode_images(
                    [r["image_path"] for r in block],
                    texts=texts,
                    batch=4 if side <= 512 else 2,
                    max_pixels=side**2,
                )
            elapsed = clock() - t
            assert mat.shape == (len(block), max(spec.dimensions)) and mat.dtype == np.float32
            assert np.allclose(np.linalg.norm(mat, axis=1), 1, atol=1e-5)
            tmp = key.with_suffix(".tmp.npz")
            np.savez(tmp, mat=mat, seconds=elapsed)
            tmp.replace(key)
        with np.load(key) as data:
            mats.append(data["mat"])
            total += float(data["seconds"])
        ids.extend(r["id"] for r in block)
        if i % 640 == 0:
            print(kind, side, len(ids), len(selected), round(total, 1), flush=True)
    return ids, np.concatenate(mats), total


def combined(base, ocr, mode, dim):
    ids, mat, _ = base
    vision = (ids, unit(mat, dim))
    if mode.startswith("mix"):
        return join_matrix((ocr[0], unit(ocr[1], dim)), vision, int(mode[3:]) / 100)
    return vision


def run(final=False, refresh=False, spec=QWEN):
    if final:
        from experiments.seal import verify

        verify("qv" if spec == QWEN else None)
        config = json.loads(spec.lock.read_text())
        assert Path("experiments/frozen.json").exists()
    if refresh and (final or spec.lock.exists()):
        raise ValueError("Not after freeze")
    split = "test" if final else "dev"
    spec.out.mkdir(exist_ok=True, parents=True)
    root = spec.storage("validation")
    rows = inputs()
    assert len(rows) == 100
    queries = pq.read_table("data/queries.parquet", filters=[("split", "=", split)]).to_pylist()
    grades = defaultdict(dict)
    for rec in pq.read_table(
        "data/qrels.parquet", filters=[("query_id", "in", [q["query_id"] for q in queries])]
    ).to_pylist():
        grades[rec["query_id"]][rec["meme_id"]] = rec["relevance"]
    enc = Encoder(spec.name)
    enc.encode(["разогрев"], True)
    if not final:
        enc.encode_images([rows[0]["image_path"]])
    query_vectors = []
    query_ms = []
    for q in queries:
        t = clock()
        query_vectors.append(enc.encode([normalize(q["query_text"])], True)[0])
        query_ms.append((clock() - t) * 1000)
    rec_ms = np.mean([r["ocr_ms"] for r in rows])
    ocr = build(enc, rows, "ocr", 0, root, refresh, final, spec)
    results = []
    pool = set()
    ranks = []
    for side in spec.sides:
        mats = {
            kind: build(enc, rows, kind, side, root, refresh, final, spec)
            for kind in ("image", "joint")
            if kind in spec.modes
        }
        for mode in spec.modes:
            base = mats["joint" if mode == "joint" else "image"]
            for dim in spec.dimensions:
                t = clock()
                ids, mat = combined(base, ocr, mode, dim)
                duration = base[2] + (ocr[2] if mode.startswith("mix") else 0) + clock() - t
                index_ms = 1000 * duration / len(rows) + (rec_ms if mode != "image" else 0)
                label = spec.method(side, mode, dim)
                raw = []
                for i, q in enumerate(queries):
                    t = clock()
                    found = dense(ids, mat, unit(query_vectors[i], dim), 10)
                    latency = query_ms[i] + 1000 * (clock() - t)
                    qid = q["query_id"]
                    score = grades_metrics(found, grades[qid], q["target_meme_id"])
                    raw.append(dict(query_ms=latency, **score))
                    ranks.append(
                        dict(query_id=qid, method=label, ids=found, query_ms=latency, **score)
                    )
                    pool.update((qid, mid) for mid in found)
                totals = {k: float(np.mean([x[k] for x in raw])) for k in score}
                p50, p95 = np.percentile([x["query_ms"] for x in raw], [50, 95])
                quality = sum(totals[k] for k in ("hit5", "mrr10", "recall10", "ndcg10")) / 4
                results.append(
                    dict(
                        model=spec.name,
                        method=label,
                        mode=mode,
                        side=side,
                        dimension=dim,
                        **totals,
                        p50_ms=p50,
                        p95_ms=p95,
                        index_ms=index_ms,
                        quality=quality,
                    )
                )
    results.sort(key=lambda x: -x["quality"])
    if final:
        assert [x for x in results if x["method"] == config["method"]]
    save_csv(spec.out / (split + ".csv"), results)
    pq.write_table(pa.Table.from_pylist(ranks), spec.out / (split + "_rankings.parquet"))
    pq.write_table(
        pa.Table.from_pylist(
            [dict(query_id=q, meme_id=k, relevance=grades[q][k]) for q, k in sorted(pool)]
        ),
        spec.out / (split + "_pool.parquet"),
    )
    print(split, results[0])


def freeze(spec=QWEN):
    import csv

    if spec.lock.exists():
        raise FileExistsError(spec.lock)
    with open(spec.out / "dev.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(spec.modes) * len(spec.sides) * len(spec.dimensions)
    allowed = [r for r in rows if float(r["index_ms"]) <= 1000 and float(r["p95_ms"]) <= 50]
    winner = max(allowed or rows, key=lambda x: (float(x["quality"]), -float(x["index_ms"])))
    cfg = dict(
        method=winner["method"],
        mode=winner["mode"],
        side=int(winner["side"]),
        dimension=int(winner["dimension"]),
        within_budget=bool(allowed),
        ocr=CYR if winner["mode"] != "image" else None,
    )
    spec.lock.write_text(json.dumps(cfg, indent=2))
    print(cfg)


def production(scope, spec=QWEN):
    cfg = json.loads(spec.lock.read_text())
    root = spec.storage(scope)
    rows = inputs(scope == "full")
    mode = cfg["mode"]
    dim = cfg["dimension"]
    t = clock()
    enc = Encoder(spec.name)
    base = build(enc, rows, "joint" if mode == "joint" else "image", cfg["side"], root, spec=spec)
    ocr = build(enc, rows, "ocr", 0, root, spec=spec) if mode.startswith("mix") else None
    ids, mat = combined(base, ocr, mode, dim)
    assert ids == [r["id"] for r in rows] and mat.shape == (len(rows), dim)
    lengths = np.linalg.norm(mat, axis=1)
    assert np.isfinite(mat).all() and (lengths > 0).all() and np.max(lengths) < 1.00001
    np.save(root / "vectors.npy", mat)
    (root / "ids.json").write_text(json.dumps(ids))
    stats = dict(
        cfg,
        count=len(rows),
        seconds=clock() - t,
        encoder_s=base[2] + (ocr[2] if ocr else 0),
        vectors=str(root),
    )
    (root / "meta.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["dev", "freeze", "test", "full", "validation"])
    p.add_argument("--measure", action="store_true")
    p.add_argument("--mistral", action="store_true")
    a = p.parse_args()
    spec = MISTRAL if a.mistral else QWEN
    if a.stage == "freeze":
        freeze(spec)
    elif a.stage in ("full", "validation"):
        production(a.stage, spec)
    else:
        run(a.stage == "test", a.measure, spec)
