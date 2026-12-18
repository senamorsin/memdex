"""Small dev-only comparison on the fixed 5000-row sample. No changes to the site."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.normalize import normalize

ROOT = Path("results/hit100_5000")
OUT = ROOT / "dev"


def queries():
    q = pq.read_table(
        "data/queries.parquet", filters=[("split", "=", "dev")]
    ).to_pylist()
    assert len(q) == 240 and len({x["target_meme_id"] for x in q}) == 60
    return q


def file(q, model):
    key = hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest()[:16]
    return OUT / f"{model}-{key}.npy"


def prepare(model):
    q = queries()
    OUT.mkdir(exist_ok=True, parents=True)
    path = file(q, model)
    if path.exists():
        return
    if model == "nf4":
        from src.nf4 import NF4Encoder

        encoder = NF4Encoder()
    elif model == "mistral":
        from src.mistral_mm import MistralEncoder

        encoder = MistralEncoder()
    else:
        raise ValueError(model)
    vec = encoder.encode([normalize(x["query_text"]) for x in q], query=True, batch=1)
    assert np.allclose(np.linalg.norm(vec, axis=1), 1, atol=1e-5)
    np.save(path, vec)
    print(model, vec.shape)


def load(path):
    return json.loads(Path(path).read_text())


def subset(ids, model, field):
    keys = set(ids)
    data = {}
    for scope in ("validation", "full"):
        root = Path("artifacts/embeddings")
        if model == "nf4":
            root = root / scope / model / field
        else:
            root = root / model / scope
        raw = np.load(root / "vectors.npy", mmap_mode="r")
        seq = load(root / "ids.json")
        assert len(seq) == len(raw) == len(set(seq))
        data.update({k: raw[i] for i, k in enumerate(seq) if k in keys})
    if field != "ocr":
        assert len(data) == 5000
    return data


def alt(a, b):
    # Alternate from each list, remove duplicates, stop at 100 unique candidates.
    return list(dict.fromkeys(x for z in zip(a, b, strict=True) for x in z))[:100]


def compare():
    from experiments.hit100_5000 import sample
    from src.retrieval import join_matrix, rrf
    from src.vision import unit

    q = queries()
    ids = load(ROOT / "ids.json")
    val, full = sample()
    assert set(ids[:100]) == val and set(ids[100:]) == full and len(ids) == 5000
    cfg = load("experiments/rerank_frozen.json")
    assert cfg["mix"] == 40
    ocr = subset(ids, "nf4", "ocr")
    desc = subset(ids, "nf4", "desc")
    img = subset(ids, "mistral", "image")
    mixed = join_matrix(
        (list(ocr), list(ocr.values())), (ids, [desc[x] for x in ids]), 0.4
    )
    assert mixed[0] == ids
    columns = {
        "base": mixed[1],
        "image": unit(np.stack([img[x] for x in ids]), 1024),
        "desc": np.stack([desc[x] for x in ids]),
    }
    refs = {}
    for m, method, channel in [
        ("dev/nf4/rankings.parquet", cfg["vlm"] + ":mix40:dense", "base"),
        ("mistral/dev_rankings.parquet", "mistral-image-448-1024", "image"),
    ]:
        refs[channel] = {
            r["query_id"]: r["ids"]
            for r in pq.read_table(
                "results/" + m,
                columns=["query_id", "ids"],
                filters=[("method", "=", method)],
            ).to_pylist()
        }
    vectors = {
        "nf4": np.load(file(q, "nf4")),
        "mistral": unit(np.load(file(q, "mistral")), 1024),
    }
    positives = {x["query_id"]: set() for x in q}
    for r in pq.read_table(
        "data/qrels.parquet",
        filters=[("relevance", ">", 0), ("query_id", "in", list(positives))],
    ).to_pylist():
        positives[r["query_id"]].add(r["meme_id"])
    results = []
    for i, x in enumerate(q):
        qid = x["query_id"]
        rankings = {}
        for name, mat in columns.items():
            vec = vectors["mistral" if name == "image" else "nf4"][i]
            order = np.argsort(-(mat @ vec), kind="stable")
            if name in refs:
                assert [ids[k] for k in order[order < 100][:10]] == refs[name][qid], (
                    qid,
                    name,
                )
            rankings[name] = [ids[k] for k in order[:100]]
        rankings["alternate"] = alt(rankings["base"], rankings["image"])
        rankings["rrf"] = rrf([rankings["base"], rankings["image"]], k=100)
        for label, items in rankings.items():
            assert len(items) == len(set(items)) == 100
            target = x["target_meme_id"]
            assert target in positives[qid]
            results.append(
                {
                    "method": label,
                    "query_id": qid,
                    "query_type": x["query_type"].split("_")[0],
                    "target": target,
                    "target_rank": items.index(target) + 1 if target in items else 101,
                    "known_rank": next(
                        (r for r, k in enumerate(items, 1) if k in positives[qid]), 101
                    ),
                    "top100": items,
                }
            )
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist(results), OUT / "rankings.parquet")
    summary = []
    for channel in rankings:
        for kind in ("all", "situation", "text", "visual", "meaning"):
            cases = [
                z
                for z in results
                if z["method"] == channel and kind in ("all", z["query_type"])
            ]
            stats = {
                f"{col}@{k}": sum(z[col + "_rank"] <= k for z in cases)
                for col in ("known", "target")
                for k in (5, 20, 100)
            }
            summary.append({"channel": channel, "type": kind, "n": len(cases), **stats})
            print(channel, kind, len(cases), *stats.values())
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        prepare(sys.argv[1])
    else:
        compare()
