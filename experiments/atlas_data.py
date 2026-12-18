"""Join the frozen quality experiment, raw per-query timings and live validation HTTP.
Only results/atlas is written. No model selection, tuning, or test queries here.
"""

import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from experiments.atlas_http import questions, method_key

OUT = Path("results/atlas")
RAW = Path("results")
FOLDERS = [RAW / "rerank", RAW / "rerank/winner"]
METRICS = "hit1 hit5 mrr10 ndcg10 recall10 map10 target5 target10 target_mrr".split()
CORE = "hit5 mrr10 ndcg10 recall10".split()
CRITERIA = "query_mean_ms p50_ms p95_ms".split()
SPLITS = {"dev": 240, "test": 160}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def k(row):
    return row["model"], method_key(row)


def validate_samples(file, subset, split, rr=False):
    """Compare every offline mean/quantile and preserve reference lists for sampled dev queries."""
    time = defaultdict(list)
    ss = defaultdict(list)
    responses = defaultdict(dict)
    cols = (
        ["query_id", "query_ms", "ids"]
        + METRICS
        + (["top_k", "alpha", "rerank_ms"] if rr else ["method"])
    )
    t = pq.read_table(file, columns=cols)
    arr = {
        c: t.column(c).to_numpy(zero_copy_only=False)
        for c in cols
        if c not in ("ids", "method", "query_id")
    }
    qids = t["query_id"].to_pylist()
    names = (
        [f"{d}:{a}" for d, a in zip(arr["top_k"], arr["alpha"])]
        if rr
        else t["method"].to_pylist()
    )
    for i, (query, name) in enumerate(zip(qids, names)):
        time[name].append(i)
        if split == "dev" and query in subset:
            responses[name][query] = t["ids"][i].as_py()
    for name, ids in time.items():
        assert (
            len(ids) == SPLITS[split]
            and len(set(qids[i] for i in ids)) == SPLITS[split]
        )
        res = {m: float(np.mean(arr[m][ids])) for m in METRICS}
        res["quality"] = sum(res[m] for m in CORE) / 4
        for c, p in [("query_ms", "")] + ([("rerank_ms", "rerank_")] if rr else []):
            z = arr[c][ids]
            assert np.isfinite(z).all() and (z >= 0).all()
            res[p + "query_mean_ms"] = float(np.mean(z))
            for q, v in zip((50, 95), np.percentile(z, [50, 95])):
                res[p + f"p{q}_ms"] = float(v)
        ss[name] = res
    return ss, responses


def offline():
    qry = {q["query_id"] for q in questions()}
    answers = {}
    catalog = []
    edge = []
    for split, n in SPLITS.items():
        items = read(RAW / split / "all_procedures.csv")
        assert len(items) == 1457 and len(set(map(k, items))) == 1457
        cache = {}
        for rank, rec in enumerate(items, 1):
            model, prof = k(rec)
            if prof.startswith(("visual-", "mistral-")):
                folder = "vision" if model == "qv" else "mistral"
                path = RAW / folder / (split + "_rankings.parquet")
            else:
                path = (
                    RAW
                    / split
                    / ("arctic" if model == "bm25s" else model)
                    / "rankings.parquet"
                )
            if path not in cache:
                cache[path] = validate_samples(path, qry, split)
            stats, reference = cache[path]
            for f, v in stats[prof].items():
                if f in rec:
                    assert np.isclose(v, float(rec[f]), atol=1e-10, rtol=0), (rec, f, v)
            out = dict(
                model=model,
                method=prof,
                split=split,
                n=n,
                position=rank,
                **stats[prof],
                index_ms=float(rec["index_ms"]),
            )
            catalog.append(out)
            if split == "dev":
                answers[model, prof] = reference[prof]
        for folder in FOLDERS:
            if not (folder / f"{split}.csv").exists():
                continue
            summary, reference = validate_samples(
                folder / f"{split}_rankings.parquet", qry, split, True
            )
            for rec in read(folder / f"{split}.csv"):
                model, key = k(rec)
                name = rec["top_k"] + ":" + str(float(rec["alpha"]))
                profile = rec["method"]
                cost = next(
                    x["index_ms"]
                    for x in catalog
                    if k(x) == (model, profile) and x["split"] == split
                )
                for f, v in summary[name].items():
                    if f in rec:
                        assert np.isclose(v, float(rec[f]), atol=1e-10, rtol=0), (f, v)
                out = dict(
                    model=model,
                    method=key,
                    split=split,
                    n=n,
                    depth=int(rec["top_k"]),
                    weight=float(rec["alpha"]),
                    **summary[name],
                    index_ms=cost,
                )
                edge.append(out)
                if split == "dev":
                    if (model, key) in answers:
                        assert answers[model, key] == reference[name]
                    answers[model, key] = reference[name]
    assert len(answers) == 1469 and len(catalog) == 2914 and len(edge) == 16
    write(OUT / "offline.csv", catalog)
    write(OUT / "rerank.csv", edge)
    checks = [
        dict(model=m, key=key, lists=lists) for (m, key), lists in answers.items()
    ]
    (OUT / "reference.json").write_text(json.dumps(checks))
    print(
        "Checked 2,914 model/split rows and 16 reranking rows against original per-query outputs."
    )


def http(partial=False):
    reference = {
        (d["model"], d["key"]): d["lists"]
        for d in json.loads((OUT / "reference.json").read_text())
    }
    seen = {}
    qids = [q["query_id"] for q in questions()]
    diffs = []
    items = []
    for file in sorted((OUT / "http").glob("*.jsonl")):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            key = (r["model"], r["key"])
            assert key not in seen and key in reference
            samples = r["sample"]
            assert [v["qid"] for v in samples] == qids
            timing = {}
            for val in ("http", "engine"):
                times = np.array([v[val] for v in samples])
                assert (times > 0).all() and np.isfinite(times).all()
                timing[val + "_mean"] = float(times.mean())
                for p, t in zip((50, 95), np.percentile(times, [50, 95])):
                    timing[val + f"_p{p}"] = float(t)
            diff = 0
            for v in samples:
                expected = reference[key][v["qid"]]
                same = expected == v["ids"]
                items.append(
                    dict(
                        model=key[0],
                        method=key[1],
                        query_id=v["qid"],
                        http_ms=v["http"],
                        engine_ms=v["engine"],
                        matching_order=int(same),
                        hits=len(v["ids"]),
                    )
                )
                if not same:
                    diff += 1
                    diffs.append(
                        dict(model=key[0], method=key[1], expected=expected, **v)
                    )
            seen[key] = dict(
                model=key[0],
                method=key[1],
                http_n=len(samples),
                different_lists=diff,
                **timing,
            )
    print(
        len(seen),
        "HTTP profiles,",
        len(items),
        "requests,",
        len(diffs),
        "different lists",
        Counter(d["model"] for d in diffs),
    )
    (OUT / "discrepancies.json").write_text(
        json.dumps(diffs, ensure_ascii=False, indent=2)
    )
    if not partial:
        assert set(seen) == reference.keys()
    write(OUT / "http-means.csv", list(seen.values()))
    write(OUT / "http-samples.csv", items)
    return seen


if __name__ == "__main__":
    import sys

    if "--reuse" not in sys.argv:
        offline()
    http("--partial" in sys.argv)
