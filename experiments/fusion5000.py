"""Dev grid and one locked evaluation on the same 5,000 IDs. See experiments/fusion5000.md."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.candidate_diagnostic import file as dev_file
from src import fusion as f
from src.normalize import normalize
from src.retrieval import Lexical, doc

ROOT = Path("results/fusion5000")
LOCK = Path("experiments/fusion_frozen.json")
POOL = Path("results/hit100_5000/ids.json")


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def start(split):
    if split == "test":
        assert load(LOCK)["ids_sha256"] == sha(POOL)
    queries = pq.read_table(
        "data/queries.parquet", filters=[("split", "=", split)]
    ).to_pylist()
    assert len(queries) == (240 if split == "dev" else 160)
    ids = load(POOL)
    assert len(ids) == len(set(ids)) == 5000
    out = ROOT / split
    out.mkdir(exist_ok=True, parents=True)
    return queries, ids, out


def per_query(split, name):
    q, _, out = start(split)
    key = out / (name + "-queries.npy")
    if key.exists():
        return
    if split == "dev" and dev_file(q, name).exists():
        np.save(key, np.load(dev_file(q, name)))
        return
    if name == "nf4" and split == "test":
        from experiments.hit100_5000 import encode

        vectors = encode(q)
    else:
        if name == "mistral":
            from src.mistral_query import MistralQueryEncoder

            enc = MistralQueryEncoder()
        else:
            from src.embeddings import Encoder

            enc = Encoder(name)
        vectors = enc.encode([normalize(x["query_text"]) for x in q], True, batch=1)
    np.save(key, vectors)


def metadata(ids):
    columns = ["id", "ocr_raw", "caption", "meaning", "tags", "use_cases"]
    mask = set(ids)
    data = {}
    for path in ("data/memes.parquet", "data/full/indexed.parquet"):
        data.update(
            {
                row["id"]: row
                for row in pq.read_table(
                    path, columns=columns, filters=[("id", "in", list(mask))]
                ).to_pylist()
            }
        )
    assert data.keys() == mask
    return data


def raw_scores(split):
    q, ids, out = start(split)
    lookup = {i: j for j, i in enumerate(ids)}
    cfg = load(LOCK) if split == "test" else None
    wanted = f.required(cfg["pool"], cfg["rank"]) if cfg else None
    raw = {}
    for tag, model in [("nf", "nf4"), ("bg", "bge"), ("image", "mistral")]:
        fields = ["image"] if tag == "image" else ["ocr", "desc", "meaning", "caption"]
        for field in fields:
            label = tag + "_" + field if tag != "image" else tag
            if wanted and label not in wanted:
                continue
            query = np.load(out / (model + "-queries.npy"))
            if tag == "image":
                from src.vision import unit

                query = unit(query, 1024)
            matrix = np.empty((len(ids), query.shape[-1]), np.float32)
            present = np.zeros(len(ids), bool)
            for scope in ("validation", "full"):
                root = Path("artifacts/embeddings")
                folder = (
                    root / model / scope
                    if tag == "image"
                    else root / scope / model / field
                )
                keys = load(folder / "ids.json")
                data = np.load(folder / "vectors.npy", mmap_mode="r")
                assert len(keys) == len(data) == len(set(keys))
                take, place = zip(
                    *[(i, lookup[k]) for i, k in enumerate(keys) if k in lookup],
                    strict=True,
                )
                matrix[list(place)] = data[list(take)]
                present[list(place)] = True
            assert np.allclose(
                np.linalg.norm(matrix[present], axis=1), 1.0, atol=1.0e-5
            )
            if field in ("desc", "image"):
                assert present.all()
            matrix[~present] = 0
            s = np.stack([matrix @ v for v in query])
            s[:, ~present] = -np.inf
            raw[label] = s
            print(label, s.shape, present.sum(), flush=True)
    if not wanted or {"lex", "words"} & wanted:
        data = metadata(ids)
        for label, field in [("lex", "ocr"), ("words", "desc")]:
            if wanted and label not in wanted:
                continue
            lex = Lexical([(i, doc(data[i], field)) for i in ids], "lemma")
            from src.normalize import tokenize

            s = np.zeros((len(q), len(ids)), np.float32)
            s[:, [lookup[i] for i in lex.ids]] = np.stack(
                [lex.model.get_scores(tokenize(x["query_text"], "lemma")) for x in q]
            )
            raw[label] = s
            print(label, s.shape, flush=True)
    np.savez(out / "raw.npz", **raw)


class Judgments:
    def __init__(self, q, ids):
        self.target = np.array([ids.index(x["target_meme_id"]) for x in q])
        self.rows = np.arange(len(q))
        self.judged = np.full((len(q), len(ids)), -1, dtype=np.int8)
        row = {x["query_id"]: i for i, x in enumerate(q)}
        pos = {x: i for i, x in enumerate(ids)}
        for x in pq.read_table(
            "data/qrels.parquet", filters=[("query_id", "in", list(row))]
        ).to_pylist():
            self.judged[row[x["query_id"]], pos[x["meme_id"]]] = x["relevance"]
        assert np.all(self.judged[self.rows, self.target] > 0)
        self.r, self.c = np.where(self.judged > 0)
        self.gains = np.maximum(0, (2.0**self.judged) - 1)
        self.discount = 1 / np.log2(2 + np.arange(10))
        self.idcg = np.sort(self.gains, axis=1)[:, -10:][:, ::-1] @ self.discount
        self.n = (self.judged > 0).sum(axis=1)

    def hits(self, score):
        # Count higher scores and stable ties in the real 5,000-row list.
        # Avoid sorting millions of irrelevant pairs on every grid point.
        best = np.full(len(score), -np.inf, dtype=np.float32)
        np.maximum.at(best, self.r, score[self.r, self.c])
        idx = np.full(len(score), score.shape[1], dtype=np.int32)
        np.minimum.at(
            idx,
            self.r,
            np.where(score[self.r, self.c] == best[self.r], self.c, score.shape[1]),
        )
        earlier = (score[:, :100] == best[:, None]) & (np.arange(100) < idx[:, None])
        return int(
            np.count_nonzero(((score > best[:, None]).sum(1) + earlier.sum(1)) < 100)
        )

    def metrics(self, order):
        assert order.shape == (len(self.rows), 100)
        labels = self.judged[self.rows[:, None], order]
        pos = labels > 0
        target = self.target[:, None] == order
        out = {}
        for prefix, x in [("hit", pos), ("target", target)]:
            for k in (1, 4, 5, 10, 20, 100):
                out[prefix + str(k)] = int(x[:, :k].any(axis=1).sum())
        out["mrr10"] = float((pos[:, :10] / np.arange(1, 11)).max(axis=1).mean())
        out["recall10"] = float((pos[:, :10].sum(axis=1) / self.n).mean())
        gain = self.gains[self.rows[:, None], order[:, :10]]
        for k in (4, 10):
            denom = (
                self.idcg
                if k == 10
                else np.sort(self.gains[:, :100], axis=1)[:, -4:][:, ::-1]
                @ self.discount[:4]
            )
            out["ndcg" + str(k)] = float(
                ((gain[:, :k] @ self.discount[:k]) / denom).mean()
            )
        out["score"] = float(
            (
                out["hit1"] / len(pos)
                + out["hit4"] / len(pos)
                + out["mrr10"]
                + out["ndcg4"]
            )
            / 4
        )
        return out


def recipes():
    # A finite grid on frozen, already indexed components. No oracle query types.
    all_text = [
        "nf_desc",
        "nf20",
        "nf40",
        "nf60",
        "nf_meaning",
        "nf_caption",
        "nf_ocr",
        "bg_desc",
        "bg40",
        "bg_meaning",
        "bg_caption",
        "bg_ocr",
    ]
    for name in all_text + ["image"]:
        yield {"method": "cos", "weights": {name: 1}}
    for method in (
        "cos",
        "z",
        "1/100",
        "10/100",
        "40/100",
        "100/100",
        "10/500",
        "60/500",
        "60/5000",
    ):
        for name in all_text:
            for img in (3, 4, 5, 6, 7):
                yield {"method": method, "weights": {name: 10 - img, "image": img}}
        for name in ("nf_desc", "nf20", "nf40", "nf60"):
            for extra in (
                "nf_meaning",
                "nf_caption",
                "bg40",
                "bg_desc",
                "bg_meaning",
                "bg_caption",
                "bg_ocr",
                "lex",
                "words",
            ):
                if extra in ("lex", "words") and method == "cos":
                    continue
                for a, b in [
                    (4, 5),
                    (5, 4),
                    (3, 5),
                    (4, 4),
                    (3, 4),
                    (3, 3),
                    (5, 3),
                    (2, 6),
                ]:
                    yield {
                        "method": method,
                        "weights": {name: a, "image": b, extra: 10 - a - b},
                    }
            if method != "cos":
                for a, b in [(4, 4), (3, 5), (5, 3), (3, 3)]:
                    yield {
                        "method": method,
                        "weights": {
                            name: a,
                            "image": b,
                            "lex": (10 - a - b) // 2,
                            "words": (10 - a - b) // 2,
                        },
                    }

    # Smaller step around the strongest families in the coarse grid.
    for method in ("cos", "z"):
        for name in ("nf10", "nf20", "nf30", "nf40", "nf50", "nf60", "nf70"):
            for img in range(7, 14):
                if img % 2 or name not in ("nf20", "nf40", "nf60"):
                    yield {"method": method, "weights": {name: 20 - img, "image": img}}
                for extra in (
                    "nf_caption",
                    "nf_meaning",
                    "bg_caption",
                    "bg_meaning",
                    "bg_ocr",
                    "bg40",
                ):
                    for aux in (1, 2, 3):
                        if (
                            img % 2 == 0
                            and aux == 2
                            and name in ("nf20", "nf40", "nf60")
                        ):
                            continue
                        yield {
                            "method": method,
                            "weights": {name: 20 - img - aux, "image": img, extra: aux},
                        }


def matrices(raw, specs):
    prev = None
    for spec in specs:
        m = spec["method"]
        if m != prev:
            cache = {}
            prev = m
        for k in spec["weights"]:
            if k not in cache:
                cache[k] = f.feature(raw, k, m)
        yield sum(w * cache[k] for k, w in spec["weights"].items())


def read_raw(out):
    with np.load(out / "raw.npz") as z:
        return dict(z)


def generate():
    q, ids, out = start("dev")
    raw = read_raw(out)
    judge = Judgments(q, ids)
    assert np.max(judge.c) < 100
    specs = list(recipes())
    results = []
    for i, (spec, scores) in enumerate(zip(specs, matrices(raw, specs), strict=True)):
        hits = judge.hits(scores)
        results.append({"index": i, "hit100": hits, "params": json.dumps(spec)})
        if i % 500 == 0:
            print(i, hits, max(x["hit100"] for x in results), flush=True)
    results.sort(key=lambda x: -x["hit100"])
    write_csv(out / "grid.csv", results)
    print("grid", len(results), "leaders", results[:6], flush=True)


def grid_leaders(out):
    with open(out / "grid.csv") as stream:
        return list(csv.DictReader(stream))


def save_order(out, name, q, ids, order, scores):
    rows = [
        {
            "query_id": x["query_id"],
            "ids": [ids[j] for j in positions],
            "similarities": score.tolist(),
        }
        for x, positions, score in zip(q, order, scores, strict=True)
    ]
    pq.write_table(pa.Table.from_pylist(rows), out / (name + ".parquet"))


def select():
    q, ids, out = start("dev")
    raw = read_raw(out)
    judge = Judgments(q, ids)
    results = grid_leaders(out)
    leaders = [x for x in results if x["hit100"] == results[0]["hit100"]]
    pools = []
    for rec in leaders:
        spec = json.loads(rec["params"])
        pool = np.argsort(-f.combine(raw, spec), axis=-1, kind="stable")[:, :100]
        assert judge.metrics(pool)["hit100"] == int(rec["hit100"])
        pools.append(pool)
    print("leaders", len(leaders), leaders[:2], flush=True)
    # Try a compact independent ordering of each tied pool before Edge.
    # No new candidate can enter outside the winning hundred.
    ranks = [
        s
        for s in recipes()
        if s["method"] in ("z", "1/100", "10/100", "40/100", "cos")
        and "image" in s["weights"]
        and (
            len(s["weights"]) == 2
            and any(k.startswith("nf") for k in s["weights"])
            or (
                "nf40" in s["weights"]
                and s["weights"].get("image") == 4
                and len(s["weights"]) == 3
            )
        )
    ]
    for rec in leaders:
        spec = json.loads(rec["params"])
        if spec not in ranks:
            ranks.append(spec)
    ranks.sort(key=lambda x: x["method"])
    all_scores = []
    best = None
    for rank, matrix in zip(ranks, matrices(raw, ranks), strict=True):
        for rec, pool in zip(leaders, pools, strict=True):
            scores = np.take_along_axis(matrix, pool, axis=1)
            positions = np.argsort(-scores, axis=1, kind="stable")
            order = np.take_along_axis(pool, positions, axis=1)
            scores = np.take_along_axis(scores, positions, axis=1)
            metric = judge.metrics(order)
            spec = {"pool": json.loads(rec["params"]), "rank": rank}
            key = (
                metric["score"],
                metric["hit1"],
                metric["hit4"],
                metric["ndcg10"],
                metric["target100"],
                -len(f.required(spec["pool"], rank)),
            )
            all_scores.append({**metric, "params": json.dumps(spec)})
            if best is None or key > best[0]:
                best = key, spec, order, scores, metric
    _, spec, order, scores, m = best
    dump(out / "shortlist.json", spec)
    save_order(out, "shortlist", q, ids, order, scores)
    write_csv(out / "ranking_grid.csv", sorted(all_scores, key=lambda x: -x["score"]))
    print("chosen", spec, m, len(all_scores), flush=True)


def raw_order(split, profile):
    q, ids, out = start(split)
    raw = read_raw(out)
    order, scores = zip(
        *(
            f.shortlist({k: v[i] for k, v in raw.items()}, profile)
            for i in range(len(q))
        ),
        strict=True,
    )
    order, scores = np.stack(order), np.stack(scores)
    if split == "dev":
        rows = pq.read_table(out / "shortlist.parquet").to_pylist()
        assert all(
            r["ids"] == [ids[j] for j in o] for r, o in zip(rows, order, strict=True)
        )
    else:
        save_order(out, "shortlist", q, ids, order, scores)
    return order, scores


def refine_order(order, scores, edge, depth, alpha, keep_first):
    if not depth:
        return order
    idx = f.refine(scores, edge, depth, alpha, keep_first)
    final = order.copy()
    final[:, :depth] = np.take_along_axis(order, idx, axis=1)
    assert np.array_equal(np.sort(order, axis=1), np.sort(final, axis=1))
    return final


def describe(out, q, ids, order, judge, mode):
    rows = []
    for i, x in enumerate(q):
        results = order[i]
        t = x["target_meme_id"]
        graded = judge.judged[i, results]
        known = np.flatnonzero(graded > 0)
        rows.append(
            {
                "query_id": x["query_id"],
                "target": t,
                "type": x["query_type"].split("_")[0],
                "first_known": int(known[0]) + 1 if len(known) else None,
                "target_rank": next(
                    (k for k, j in enumerate(results, 1) if ids[j] == t), None
                ),
                "ids": [ids[j] for j in results],
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), out / (mode + ".parquet"))
    return judge.metrics(order)


def finalize(split):
    q, ids, out = start(split)
    profile = load(out / "shortlist.json") if split == "dev" else load(LOCK)
    judge = Judgments(q, ids)
    raw = read_raw(out)
    order, scores = raw_order(split, profile)
    rows = (
        pq.read_table(out / "edge.parquet").to_pylist()
        if split == "dev" or profile["depth"]
        else []
    )
    if rows:
        for i, r in enumerate(rows):
            assert r["query_id"] == q[i]["query_id"] and r["ids"] == [
                ids[j] for j in order[i, : len(r["ids"])]
            ]
        logits = np.asarray([r["scores"] for r in rows], np.float32)
    else:
        logits = None
    if split == "dev":
        assert not LOCK.exists()
        results = []
        for depth in (0, 4, 8, 12, 16, 20, 24, 28, 32):
            for alpha in (
                [0]
                if not depth
                else [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0]
            ):
                for keep_first in [False, True] if depth else [False]:
                    reranked = refine_order(
                        order, scores, logits, depth, alpha, keep_first
                    )
                    results.append(
                        {
                            "depth": depth,
                            "alpha": alpha,
                            "keep_first": keep_first,
                            **judge.metrics(reranked),
                        }
                    )
        results.sort(
            key=lambda m: (
                m["hit100"],
                m["score"],
                m["hit1"],
                m["hit4"],
                m["ndcg10"],
                m["target100"],
                -m["depth"],
            ),
            reverse=True,
        )
        write_csv(out / "edge_grid.csv", results)
        top = results[0]
        profile.update(
            depth=top["depth"],
            alpha=top["alpha"],
            keep_first=top["keep_first"],
            batch_size=4,
            ids_sha256=sha(POOL),
            candidate_count=100,
            fetch=4,
            selection="dev known Hit@100, then mean(Hit@1,Hit@4,MRR@10,NDCG@4)",
            backbone=load("experiments/frozen.json")["production"],
            visual=load("experiments/mistral_frozen.json")["method"],
            grids={
                p: sha(out / p)
                for p in ["grid.csv", "ranking_grid.csv", "edge_grid.csv"]
            },
        )
    else:
        assert all(sha(ROOT / "dev" / p) == h for p, h in profile["grids"].items())
    final = refine_order(
        order, scores, logits, profile["depth"], profile["alpha"], profile["keep_first"]
    )
    metrics = {"n": len(q)}
    for mode, spec in [
        ("base", {"method": "cos", "weights": {"nf40": 1}}),
        ("image", {"method": "cos", "weights": {"image": 1}}),
        ("pool", profile["pool"]),
    ]:
        positions = np.argsort(-f.combine(raw, spec), axis=-1, kind="stable")[:, :100]
        if mode == "base":
            # The historical endpoint blends the document vectors before the dot product.
            # Float32 rounding can swap near-tied documents if the two scores are blended later.
            from experiments.hit100_5000 import matrix, sample

            val, extra = sample()
            original = load("experiments/rerank_frozen.json")
            a, ma = matrix("validation", val, original)
            b, mb = matrix("full", extra, original)
            assert a + b == ids
            merged = np.concatenate([ma, mb])
            exact = np.stack(
                [
                    np.argsort(-(merged @ v), kind="stable")[:100]
                    for v in np.load(out / "nf4-queries.npy")
                ]
            )
            assert np.array_equal(np.sort(exact, axis=1), np.sort(positions, axis=1))
            positions = exact
        metrics[mode] = describe(out, q, ids, positions, judge, mode)
    metrics["candidates"] = describe(out, q, ids, order, judge, "candidates")
    metrics["auto"] = describe(out, q, ids, final, judge, "auto")
    assert metrics["base"]["hit100"] == (209 if split == "dev" else 132)
    if split == "dev":
        assert metrics["auto"]["hit100"] == int(grid_leaders(out)[0]["hit100"])
        dump(LOCK, profile)
    else:
        old = pq.read_table("results/hit100_5000/test.parquet").to_pylist()
        base = pq.read_table(out / "base.parquet").to_pylist()
        assert all(x["top100"] == y["ids"] for x, y in zip(old, base, strict=True))
    dump(out / "metrics.json", metrics)
    print(profile, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["prepare", "raw", "grid", "select", "test-shortlist", "finish"],
    )
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--model", choices=["mistral", "nf4", "bge"])
    args = parser.parse_args()
    if args.stage == "prepare":
        per_query(args.split, args.model)
    if args.stage == "raw":
        raw_scores(args.split)
    if args.stage in ("grid", "select"):
        assert args.split == "dev" and not LOCK.exists()
        generate() if args.stage == "grid" else select()
    if args.stage == "test-shortlist":
        raw_order("test", load(LOCK))
    if args.stage == "finish":
        finalize(args.split)
