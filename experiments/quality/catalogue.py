"""Score the existing search index offline. No mutation of catalogue or retrieval weights."""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.prepare_quality import order, reason
from experiments.quality.context import (
    BASE,
    FROZEN,
    OUT,
    ROOT,
    digest,
    embed,
    indexed,
    mem_manifests,
    put,
    read,
)
from experiments.quality.encode import load
from experiments.quality.model import M, N, gather, predict
from experiments.quality.train import load_params, verify_freeze
from src.moderation import WEIGHTS, WORK, norm

SCORES = ROOT / "catalogue/scores.parquet"
POOL = ROOT / "catalogue/pool.json"
PRIORITY = ROOT / "catalogue/priority.json"
PROPOSALS = ROOT / "catalogue/proposals.json"
LIMITS = {"top": 80, "random": 80, "middle": 28, "bottom": 28, "split": 28}
COLUMNS = [
    "id",
    "image_path",
    "phash",
    "sha256",
    "language",
    "ocr_status",
    "ocr_confidence",
    "ocr_raw",
    "caption",
    "meaning",
    "safety_labels",
    "topics",
    "tags",
    "vlm_status",
]


def corpus():
    r = pq.read_table(BASE / "indexed.parquet", columns=COLUMNS).to_pylist()
    rows = {x["id"]: x for x in r}
    if len(r) != len(rows) or len({x["sha256"] for x in r}) != len(r):
        raise ValueError("duplicate index keys")
    return rows


def score(rows):
    version = verify_freeze()
    keys = list(rows)
    data = {
        name: (
            embed(ROOT / "catalogue", name, keys)
            if name.startswith("qv_") or name == "mistral_crop"
            else indexed(name, keys)
        )
        for name in version["features"]
    }
    pred = predict(load_params(), data, version["mode"])
    out = []
    for i, k in enumerate(keys):
        r = rows[k]
        domain = (
            "other_language"
            if r["language"] != "ru"
            else "no_text"
            if r["ocr_status"] != "ok"
            else "low_ocr"
            if (r["ocr_confidence"] or 0) < 0.89
            else "ru_text"
        )
        out.append(
            {
                "id": k,
                "sha256": r["sha256"],
                "domain": domain,
                "funny": float(pred[i, 0]),
                "current": float(pred[i, 1]),
                "both": float(pred[i, 2]),
                "direct": float(pred[i, 3]),
            }
        )
    t = pa.Table.from_pylist(out).replace_schema_metadata(
        {"model": digest(FROZEN), "scale": "decision margins, not probabilities"}
    )
    SCORES.parent.mkdir(exist_ok=True, parents=True)
    tmp = SCORES.with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd")
    tmp.replace(SCORES)
    return {x["id"]: x for x in out}


def signatures(s):
    return re.sub(r"[^а-яa-z0-9]", "", norm(s))


def exclude_similar(rows, keys):
    """Fixed order independent of scores. Each retained item is far from all earlier retained items."""
    reserved = [r["id"] for p in mem_manifests(True) for r in read(p)["items"]]
    weak = list(load(ROOT / "weak/images.parquet"))
    samples = gather(reserved, (M, N))
    keys = sorted(keys, key=lambda k: order(k, "dedup-catalogue"))
    valid = np.ones(len(keys), dtype=bool)
    stats = {}
    features = {}
    for field, cutoff in ((M, 0.90), (N, 0.94)):
        bank = np.vstack([samples[field], embed(ROOT / "weak", field, weak)])
        matrix = indexed(field, keys)
        features[field] = matrix
        similarity = (matrix @ bank.T).max(1)
        valid &= similarity < cutoff
        stats[field] = {
            "study_neighbors": int((similarity >= cutoff).sum()),
            "max": float(similarity.max()),
        }
    stats["excluded_neighbors"] = int((~valid).sum())
    # No near duplicates within the two arms. Enforce pHash, visual and text similarity.
    packed = np.array([int(rows[k]["phash"], 16) for k in keys], dtype=np.uint64)
    captions = set()
    accepted = []
    for start in range(0, len(keys), 384):
        block = slice(start, start + 384)
        neighbors = (features[M][block] @ features[M].T >= 0.90) | (
            features[N][block] @ features[N].T >= 0.94
        )
        for j, near in enumerate(neighbors):
            i = j + start
            if not valid[i]:
                continue
            sig = signatures(rows[keys[i]]["ocr_raw"])
            if len(sig) < 5 or sig in captions:
                continue
            accepted.append(keys[i])
            captions.add(sig)
            valid[near] = False
            valid[np.bitwise_count(packed ^ packed[i]) <= 8] = False
    stats["within_archive"] = len(keys) - len(accepted) - stats["excluded_neighbors"]
    return accepted, stats


def propose(candidates, scored):
    order_for = lambda k: order(k, "outside-top")
    ranked = sorted(candidates, key=lambda k: (-scored[k]["both"], k))
    reserved = set()
    pools = {}

    def take(name, seq):
        selected = [k for k in seq if k not in reserved][: LIMITS[name]]
        if len(selected) != LIMITS[name]:
            raise ValueError("Not enough candidates")
        reserved.update(selected)
        pools[name] = selected

    # Draw the control outside a fixed top stratum before selecting display examples.
    take("top", ranked)
    take("random", sorted(ranked, key=order_for))
    take("bottom", reversed(ranked))
    take(
        "middle",
        [
            ranked[i]
            for i in sorted(range(len(ranked)), key=lambda i: abs(i - len(ranked) / 2))
        ],
    )
    take(
        "split",
        sorted(ranked, key=lambda k: -abs(scored[k]["funny"] - scored[k]["current"])),
    )
    return ranked, pools


def run():
    rows = corpus()
    scored = score(rows)
    counts = Counter(r["domain"] for r in scored.values())
    print("archive", dict(counts), flush=True)
    facets = load(BASE / "facets.parquet")
    vision = {}
    with (WORK / f"vision-{WEIGHTS[:12]}.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            vision[rec["sha256"]] = rec["scores"]
    candidates = []
    excluded = Counter()
    for k, row in rows.items():
        if facets[k]["sha256"] != row["sha256"]:
            raise ValueError("facet mismatch")
        if not facets[k]["visible"] or facets[k]["adult"] or facets[k]["review"]:
            why = "old_hold"
        elif row["language"] != "ru":
            why = "other_language"
        elif Path(row["image_path"]).suffix.lower() != ".jpg":
            why = "not_jpeg"
        else:
            why = reason(row, vision[row["sha256"]])
        if why:
            excluded[why] += 1
        else:
            candidates.append(k)
    print("eligible", len(candidates), dict(excluded), flush=True)
    acceptable, neighbors = exclude_similar(rows, candidates)
    ranked, pools = propose(acceptable, scored)
    priority = sorted(
        [k for group in pools.values() for k in group],
        key=lambda k: order(k, "private-check"),
    )
    put(PRIORITY, priority, lock=True)
    put(POOL, ranked, lock=True)
    put(PROPOSALS, pools, lock=True)
    summary = {}
    for axis in ("funny", "current", "both"):
        v = np.array([scored[k][axis] for k in ranked])
        summary[axis] = {
            "quantiles": np.quantile(v, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
            "above_boundary": int((v >= 0).sum()),
        }
    stats = {
        "total": len(rows),
        "domains": dict(counts),
        "screened_out": dict(excluded),
        "dedup": neighbors,
        "comparison_pool": len(ranked),
        "distribution": summary,
        "scoring_hash": digest(SCORES),
        "frozen": digest(FROZEN),
    }
    put(OUT / "catalogue.json", stats)
    print(len(ranked), neighbors, summary, flush=True)


if __name__ == "__main__":
    run()
