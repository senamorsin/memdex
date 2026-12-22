"""CPU replay of personalization on public, frozen candidates and synthetic histories."""

import argparse
import csv
import hashlib
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.personalization_metrics import (
    aggregate,
    relevance,
    temporal_split,
)
from src.personal_metrics import changes, coverage
from src.personalization import Personalizer, exact_search

SIZES = (0, 1, 5, 10, 20, 50, 100, 200, 201)
KINDS = ("single", "mixed", "random")
OUTPUT = Path("results/personalization")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def catalogue(scope):
    """Reuse the production screening and duplicate policy without loading Search."""
    from src.api import CatalogueData

    source = CatalogueData(scope)
    if source.cleared is None:
        raise ValueError("A screened catalogue is required")
    root = Path("artifacts/embeddings/mistral") / scope
    ids = json.loads((root / "ids.json").read_text())
    matrix = np.load(root / "vectors.npy", mmap_mode="r")
    if source.final:
        ids, matrix = source.final.channel(ids, matrix, "mistral")
    model = Personalizer(ids, matrix, source.catalogue.items, source.catalogue.aliases)
    version = {
        "scope": scope,
        "active": len(model.items),
        "vectors": len(model.position),
        "index_meta": source.meta,
        "embedding": json.loads((root / "meta.json").read_text()),
        "active_sha256": digest(
            [(k, source.cleared[k], v) for k, v in model.items.items()]
        ),
        "aliases_sha256": digest(model.aliases),
        "id_order_sha256": digest(ids),
        "matrix_sha256": hashlib.sha256(memoryview(matrix).cast("B")).hexdigest(),
    }
    return model, version


def controls(model, scope, split, limit, seed):
    """A saved hybrid shortlist for full, or a completely graded validation pool."""
    full = scope == "full"
    base = Path("data/validation5000/final" if full else "data")
    queries = pq.read_table(
        base / "queries.parquet", filters=[("split", "=", split)]
    ).to_pylist()
    chosen = list(range(len(queries)))
    random.Random(seed).shuffle(chosen)
    if limit:
        chosen = chosen[:limit]
    wanted = {queries[i]["query_id"] for i in chosen}
    filters = [("query_id", "in", list(wanted))]
    judgments = defaultdict(dict)
    for row in pq.read_table(base / "qrels.parquet", filters=filters).to_pylist():
        key = model.aliases.get(row["meme_id"], row["meme_id"])
        if key in model.items:
            grades = judgments[row["query_id"]]
            grades[key] = max(grades.get(key, 0), row["relevance"])
    if full:
        root = Path("results/validation5000/run")
        path = root / "ranks.parquet"
        ranks = {
            r["query_id"]: r["after"]
            for r in pq.read_table(
                path, columns=["query_id", "after"], filters=filters
            ).to_pylist()
        }
        pinned = json.loads((root / "profile.json").read_text())["keep_first"]
    else:
        from src.retrieval import Lexical

        path = Path("results/fusion5000") / split / "mistral-queries.npy"
        vectors = np.load(path, mmap_mode="r")
        if vectors.shape != (len(queries), model.vectors.shape[1]):
            raise ValueError("Unexpected validation query matrix")
        lexical = Lexical.load(Path("artifacts/indexes/validation/ocr"))

    cases = []
    for i in chosen:
        q = queries[i]
        qid = q["query_id"]
        mode = "auto"
        if full:
            candidates = ranks[qid]
        elif q["query_type"] == "text":
            mode = "bm25"
            candidates = lexical.search(q["query_text"], 100)
        else:
            mode = "mistral"
            order = np.argsort(-(model.vectors @ vectors[i]), kind="stable")
            candidates = [model.ids[j] for j in order]
        ids = model._visible(candidates)
        target = model.aliases.get(q["target_meme_id"], q["target_meme_id"])
        cases.append(
            {
                "query_id": qid,
                "text": q["query_text"],
                "type": q["query_type"],
                "group": target if target in model.items else None,
                "mode": mode,
                "pinned": bool(full and pinned),
                "candidates": ids,
                "judgments": judgments[qid],
            }
        )
    return cases, {
        "source": str(path),
        "source_sha256": file_digest(path),
        "queries_sha256": file_digest(base / "queries.parquet"),
        "qrels_sha256": file_digest(base / "qrels.parquet"),
        "split": split,
        "filters": "public representatives, no emotion filter",
        "retrieval": "archived edge top 100"
        if full
        else "Mistral dense, BM25 for text",
    }


def synthetic(model, count, seed):
    """Latest first. Build one-topic, interleaved two-topic and random histories."""
    rng = random.Random(seed)
    universe = list(model.position)
    sizes = [v for v in SIZES if v <= len(universe)]
    by_topic = defaultdict(list)
    for key in universe:
        for t in (model.items[key] or {}).get("topics") or []:
            by_topic[t].append(key)
    for i in range(count):
        size = sizes[i % len(sizes)]
        kind = KINDS[(i // len(sizes)) % len(KINDS)]
        if not size or kind == "random":
            yield kind, rng.sample(universe, size)
            continue
        pools = [values for values in by_topic.values() if len(values) >= size]
        n = 1 if kind == "single" else 2
        if len(pools) >= n:
            samples = [rng.sample(group, size) for group in rng.sample(pools, n)]
        else:
            # Small validation catalogue has no production topic labels.
            anchors = rng.sample(universe, n)
            samples = []
            for vec in model._units(anchors):
                order = np.argsort(-(model.vectors @ vec) * model.scale, kind="stable")
                samples.append(
                    [model.ids[j] for j in order if model.ids[j] in model.position][
                        :size
                    ]
                )
        merged = dict.fromkeys(k for block in zip(*samples, strict=True) for k in block)
        yield kind, list(merged)[:size]


def variants(model, case, profile):
    original = case["candidates"]
    yield "A", "A", original, original
    exact = exact_search(case["text"], case["mode"])
    for arm, weight, topics in [
        ("B", 0.05, False),
        ("C", 0.10, False),
        ("D", 0.10, True),
    ]:
        ids = (
            original
            if exact
            else model.personal(
                original,
                profile,
                weight=weight,
                categories=topics,
                keep_first=case["pinned"],
            )
        )
        if (exact and ids != original) or ids[20:] != original[20:]:
            raise ValueError("Protected order changed")
        if case["pinned"] and ids[:1] != original[:1]:
            raise ValueError("Pinned ID moved")
        if arm == "C":
            profile_only = ids
        if arm == "D":
            yield arm, "C", profile_only, ids
        else:
            yield arm, "A", original, ids
    if exact:
        # The HTTP API bypasses Discovery entirely on protected requests.
        return
    control = [key for key in original if key not in profile.excluded]
    for lam in (1.0, 0.9, 0.8, 0.7):
        ids = model.discover(original, profile, diversity=lam)
        if sorted(ids) != sorted(control) or (lam == 1 and ids != control):
            raise ValueError("Discovery lost the common pool or changed its control")
        yield f"E{lam:.1f}", "E1.0", control, ids


def feed_variants(model, known, rng):
    profile = model.profile(known)
    pool = [k for k in model.position if k not in profile.excluded]
    baseline = model.feed(model.profile(known, baseline=True), k=20, diversity=1)
    yield "random", baseline, rng.sample(pool, min(20, len(pool)))
    yield "mean", baseline, baseline
    yield "recent", baseline, model.feed(profile, k=20, diversity=1)
    yield "mmr", baseline, model.feed(profile, k=20, diversity=0.8)
    yield "centers3", baseline, model.feed(profile, k=20, diversity=0.8, centers=3)


def paired_row(
    model,
    *,
    query,
    query_type,
    pid,
    kind,
    size,
    arm,
    ref,
    reference,
    ids,
    saved,
    grades=None,
    held=None,
):
    if (held is not None or arm.startswith("E")) and saved.intersection(ids):
        raise ValueError("Saved ID leaked into recommendations")

    def score(order):
        stats = coverage(model, order, saved)
        if held is None:
            stats.update(relevance(order, grades))
            stats.update(changes(reference, order))
        else:
            stats["recall20"] = len(held.intersection(order[:20])) / len(held)
        return stats

    base = score(reference)
    result = score(ids)
    if base["diversity10"] is None or result["diversity10"] is None:
        base["diversity10"] = result["diversity10"] = None
    return {
        "query": query,
        "type": query_type,
        "profile": pid,
        "kind": kind,
        "size": size,
        "variant": arm,
        "reference": ref,
        "metrics": result,
        "control": base,
    }


def run_cases(model, cases, histories, seed, pool):
    rng = random.Random(seed)
    profiles = [model.profile(saved) for _, saved in histories]
    for case in cases:
        qid = case["query_id"]
        for pid, profile in enumerate(profiles):
            for arm, ref, control, ids in variants(model, case, profile):
                pool[qid].update(ids[:10])
                row = paired_row(
                    model,
                    query=qid,
                    query_type=case["type"],
                    pid=pid,
                    kind=histories[pid][0],
                    size=len(profile.excluded),
                    arm=arm,
                    ref=ref,
                    reference=control,
                    ids=ids,
                    saved=profile.excluded,
                    grades=case["judgments"],
                )
                yield row, ids
    for pid, (kind, saved) in enumerate(histories):
        split = temporal_split(model, saved)
        if split:
            known, held = split
            for arm, base, ids in feed_variants(model, known, rng):
                row = paired_row(
                    model,
                    query="",
                    query_type="feed",
                    pid=pid,
                    kind=kind,
                    size=len(known) + len(held),
                    arm=arm,
                    ref="mean",
                    reference=base,
                    ids=ids,
                    saved=set(known),
                    held=held,
                )
                yield row, ids


def export_rows(out, observations):
    """Write all ranked IDs and per-pair metrics, without raw profile histories."""
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = None
        for row, ids in observations:
            fields = {k: v for k, v in row.items() if k not in ("metrics", "control")}
            values = dict.fromkeys(
                (
                    "recall20",
                    "ndcg10",
                    "hit1",
                    "hit10",
                    "mrr10",
                    "known_hit10",
                    "judged_fraction",
                    "zero_ideal",
                    "graded",
                    "changed10",
                    "rank_shift20",
                    "overlap10",
                )
            )
            values.update(row["metrics"])
            entry = {
                **fields,
                **values,
                "ids20": json.dumps(ids[:20], separators=(",", ":")),
                "order_sha256": digest(ids),
            }
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=entry)
                writer.writeheader()
            writer.writerow(entry)
            yield row


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def import_labels(path, cases, model):
    by_id = {row["query_id"]: row for row in cases}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            qid, key = row["query_id"], row["id"]
            if qid not in by_id or key not in model.items or (qid, key) in seen:
                raise ValueError("Unknown or repeated annotation pair")
            seen.add((qid, key))
            if row["grade"] not in {"0", "1", "2"}:
                raise ValueError("Enter 0, 1 or 2 for every pair")
            by_id[qid]["judgments"][key] = int(row["grade"])
    return seen


def export_pool(cases, pool, seed):
    labels = []
    for case in cases:
        qid = case["query_id"]
        text = case["text"]
        # A query is data, never a spreadsheet formula.
        if text.lstrip().startswith(("=", "+", "-", "@")):
            text = "'" + text
        for key in sorted(pool[qid]):
            labels.append(
                {
                    "query_id": qid,
                    "text": text,
                    "id": key,
                    "url": f"http://127.0.0.1:8731/image/{key}",
                    "grade": "",
                }
            )
    random.Random(seed).shuffle(labels)
    return labels


def replay(args):
    out = args.out or OUTPUT / args.scope / args.split
    out.mkdir(parents=True, exist_ok=True)
    model, version = catalogue(args.scope)
    cases, source = controls(model, args.scope, args.split, args.limit, args.seed)
    histories = list(synthetic(model, args.profiles, args.seed))
    snapshot = {
        "index": version,
        "source": source,
        "seed": args.seed,
        "synthetic_profiles": len(histories),
        "profiles_sha256": digest(histories),
        "code": {
            str(p): file_digest(p)
            for p in (
                Path("src/personalization.py"),
                Path("src/personal_metrics.py"),
                Path("experiments/personalization.py"),
                Path("experiments/personalization_metrics.py"),
            )
        },
        "cases": cases,
    }
    snapshot_file = out / "snapshot.json"
    if snapshot_file.exists() and json.loads(snapshot_file.read_text()) != snapshot:
        raise ValueError(
            "Inputs or ranking code changed. Choose a new --out directory."
        )
    snapshot_file.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
    seen = import_labels(args.grades, cases, model) if args.grades else None
    pool = defaultdict(set)
    stream = run_cases(model, cases, histories, args.seed, pool)
    # Validate grades before replacing any existing CSVs. Never erase a filled ballot.
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        scores = aggregate(
            export_rows(tmp / "pairs.csv", stream),
            seed=args.seed,
            samples=args.bootstrap,
        )
        labels = export_pool(cases, pool, args.seed)
        if seen is not None and seen != {(r["query_id"], r["id"]) for r in labels}:
            raise ValueError("Annotations must cover exactly the pooled top tens")
        write_csv(tmp / "summary.csv", scores)
        if labels and not (out / "blind_pool.csv").exists():
            write_csv(tmp / "blind_pool.csv", labels)
        for path in tmp.iterdir():
            path.replace(out / path.name)
    grades = [grade for case in cases for grade in case["judgments"].values()]
    manifest = {
        "snapshot_sha256": file_digest(snapshot_file),
        "queries": len(cases),
        "synthetic_profiles": len(histories),
        "catalogue": version["active"],
        "queried_with_grades": sum(bool(c["judgments"]) for c in cases),
        "protected_queries": sum(exact_search(c["text"], c["mode"]) for c in cases),
        "queries_without_positive_grade": sum(
            bool(c["judgments"]) and not any(c["judgments"].values()) for c in cases
        ),
        "grade2_fraction": grades.count(2) / len(grades) if grades else None,
        "pooled_pairs": len(labels),
        "grades_sha256": file_digest(args.grades) if args.grades else None,
        "bootstrap": args.bootstrap,
        "numpy": np.__version__,
        "csv_sha256": {f: file_digest(out / f) for f in ("pairs.csv", "summary.csv")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["full", "validation"], default="full")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--limit", type=int, default=20, help="Number of queries, 0 for all"
    )
    parser.add_argument("--profiles", type=int, default=54)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--grades", type=Path)
    args = parser.parse_args()
    if args.limit < 0 or args.profiles < 1 or args.bootstrap < 0:
        parser.error("Expected nonnegative limits and at least one profile")
    replay(args)


if __name__ == "__main__":
    main()
