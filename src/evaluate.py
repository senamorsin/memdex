"""Frozen test access only after dev selection. Compare each pipeline at batch=1 for queries."""

import argparse
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.embeddings import Encoder, vectors
from src.normalize import normalize
from src.profiles import source
from src.retrieval import Lexical, dense, doc, join_matrix, rrf

clock = time.perf_counter


def grades_metrics(ids, g, target):
    # Condensed ranking in case external qrels are partial.
    rel = [g[id] for id in ids if id in g][:10]
    hits = [i + 1 for i, v in enumerate(rel) if v > 0]

    def dcg(xs):
        return sum((2**v - 1) / math.log2(i + 2) for i, v in enumerate(xs[:10]))

    positive = sum(v > 0 for v in g.values())
    return dict(
        hit1=int(1 in hits),
        map10=sum(i / r for i, r in enumerate(hits, 1)) / min(positive, 10),
        hit5=int(bool(hits) and hits[0] <= 5),
        mrr10=1 / hits[0] if hits else 0,
        ndcg10=dcg(rel) / dcg(sorted(g.values(), reverse=True)),
        recall10=len(hits) / sum(v > 0 for v in g.values()),
        target5=int(target in ids[:5]),
        target10=int(target in ids[:10]),
        target_mrr=1 / (ids.index(target) + 1) if target in ids[:10] else 0,
    )


def save_csv(path, rows):
    with open(path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def channel_fingerprint(key, spec, items):
    return hashlib.sha256(json.dumps([key, spec, items], sort_keys=True).encode()).hexdigest()


def experiment(split, model, only=None, measure=False):
    if split == "test":
        from experiments.seal import verify

        config = verify(model)
        if measure or only != config["variants"]:
            raise ValueError("Final evaluation requires the frozen variant list")
    elif Path("experiments/sealed.json").exists():
        raise RuntimeError("The dev artifacts are sealed")
    out = Path("results") / split / model
    out.mkdir(exist_ok=True, parents=True)
    queries = pq.read_table("data/queries.parquet", filters=[("split", "=", split)]).to_pylist()
    gs = defaultdict(dict)
    for r in pq.read_table(
        "data/qrels.parquet", filters=[("query_id", "in", [q["query_id"] for q in queries])]
    ).to_pylist():
        gs[r["query_id"]][r["meme_id"]] = r["relevance"]
    assert len(queries) == (240 if split == "dev" else 160)
    enc = Encoder(model)
    enc.encode(["разогрев"], True)
    qvec = []
    qtime = []
    for r in queries:
        t = clock()
        qvec.append(enc.encode([normalize(r["query_text"])], True)[0])
        qtime.append((clock() - t) * 1000)
    matrices = {}
    base = {}
    ms = {}
    build = {}
    cost = {}
    summary = []
    pool = set()
    ranks = []

    def report(name, keys):
        rows = []
        times = []
        for i, r in enumerate(queries):
            t = clock()
            lists = [base[key][i] for key in keys]
            ids = lists[0][:10] if len(keys) == 1 else rrf(lists)
            times.append(
                (clock() - t) * 1000
                + sum(ms[key][i] for key in keys)
                + (qtime[i] if any(k.endswith(":dense") for k in keys) else 0)
            )
            qid = r["query_id"]
            pool.update((qid, id) for id in ids)
            metrics = grades_metrics(ids, gs[qid], r["target_meme_id"])
            rows.append(metrics)
            ranks.append(dict(query_id=qid, method=name, ids=ids, query_ms=times[-1], **metrics))
        sources = {s: x for key in keys for s, x in cost[key].items()}
        summary.append(
            dict(
                model=model,
                method=name,
                **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                index_ms=sum(sources.values()) + sum(build[k] for k in keys),
            )
        )

    def index(path, kind, extras):
        name = path.stem
        rows = pq.read_table(path).to_pylist()
        assert len(rows) == len(set(r["id"] for r in rows)) == 100, name
        expenses = {name: float(np.mean([r[kind + "_ms"] for r in rows]))}
        expenses.update(extras)
        items = [(r["id"], doc(r, "ocr" if kind == "ocr" else "desc")) for r in rows]
        for mode in ["raw", "norm", "lemma", "dense"] if kind == "ocr" else ["lemma", "dense"]:
            key = name + ":" + mode
            cost[key] = expenses
            cache = Path("results/dev") / model / (key + ".json")
            context = Path("experiments/encoders.json")
            spec = json.loads(context.read_text())["models"][model] if context.exists() else model
            fingerprint = channel_fingerprint(key, spec, items)
            old = json.loads(cache.read_text()) if cache.exists() else None
            new = not isinstance(old, dict) or old.get("fingerprint") != fingerprint
            if split == "test" and new:
                raise ValueError("Inputs changed after dev: " + key)
            t = clock()
            if mode == "dense":
                ids, mat = vectors(
                    enc,
                    [(id, normalize(x)) for id, x in items],
                    Path("artifacts/embeddings") / model / name,
                    refresh=measure or (isinstance(old, dict) and new),
                    readonly=split == "test",
                )
                matrices[key] = (ids, mat)
            else:
                lex = Lexical(items, mode)
            build[key] = (clock() - t) * 10
            # Keep dev costs for the exact same inputs. --measure refreshes every document vector.
            if measure or old is None or (isinstance(old, dict) and new):
                pass
            elif isinstance(old, dict):
                build[key] = old["ms"]
            else:
                build[key] = float(old)
            if split == "dev":
                cache.write_text(json.dumps(dict(fingerprint=fingerprint, ms=build[key])))
            base[key] = []
            ms[key] = []
            for i, r in enumerate(queries):
                t = clock()
                result = (
                    dense(ids, mat, qvec[i]) if mode == "dense" else lex.search(r["query_text"])
                )
                ms[key].append((clock() - t) * 1000)
                base[key].append(result)
            report(key, [key])
        report(name + ":rrf", [name + ":lemma", name + ":dense"])

    for p in sorted(Path("results/ocr").glob("*.parquet")):
        if only and p.stem not in only:
            continue
        if pq.ParquetFile(p).metadata.num_rows == 100:
            index(p, "ocr", {})
    for p in sorted(Path("results/vlm").glob("*.parquet")):
        if only and p.stem not in only:
            continue
        if pq.ParquetFile(p).metadata.num_rows != 100:
            continue
        ocr = source(p.stem)
        index(p, "vlm", cost[ocr + ":dense"] if ("_ocr" in p.stem or "balanced" in p.stem) else {})
        for mode, keys in [
            ("hybrid", [ocr + ":lemma", p.stem + ":dense"]),
            ("all", [ocr + ":lemma", ocr + ":dense", p.stem + ":lemma", p.stem + ":dense"]),
        ]:
            report(p.stem + ":" + mode, keys)
        for percent in (20, 40, 60):
            a, b = ocr + ":dense", p.stem + ":dense"
            key = p.stem + ":mix" + str(percent) + ":dense"
            cost[key] = cost[a] | cost[b]
            t = clock()
            ids, mat = join_matrix(matrices[a], matrices[b], percent / 100)
            build[key] = build[a] + build[b] + (clock() - t) * 10
            base[key] = []
            ms[key] = []
            for vec in qvec:
                t = clock()
                base[key].append(dense(ids, mat, vec))
                ms[key].append((clock() - t) * 1000)
            report(key, [key])
    save_csv(out / "metrics.csv", sorted(summary, key=lambda x: -x["ndcg10"]))
    pq.write_table(pa.Table.from_pylist(ranks), out / "rankings.parquet")
    pq.write_table(
        pa.Table.from_pylist(
            [dict(query_id=q, meme_id=id, relevance=gs[q].get(id)) for q, id in sorted(pool)]
        ),
        out / "pool.parquet",
    )
    print(split, model, len(summary), len(pool), sorted(summary, key=lambda r: -r["ndcg10"])[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure and args.final:
        parser.error("Do not remeasure document build on test")
    if args.final:
        freeze = json.loads(Path("experiments/frozen.json").read_text())
        assert args.model in freeze["models"]
        experiment("test", args.model, freeze["variants"])
    else:
        experiment("dev", args.model, measure=args.measure)
