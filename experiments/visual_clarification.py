"""Offline dev diagnostic for three visual examples. Never infer user choices."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_metrics import DATA, RUN

VISUAL = Path("artifacts/embeddings/mistral/full")
OUTPUT = Path("results/planning/visual_clarification.json")


def proposals(similarities):
    # First card plus two diverse examples on the first page. Avoid a trivial
    # jump to the selected exemplar by leaving it out of the follow-up list.
    seen = [0]
    for _ in range(2):
        nearest = np.max(similarities[:12, seen], axis=1)
        nearest[seen] = np.inf
        seen.append(int(np.argmin(nearest)))
    return seen


def followup(similarity, selected):
    # Re-order the unseen candidates (13..40), expose the first 12 on turn 2.
    # Retain retrieval rank as a weak prior rather than hard-filtering.
    original = 1 / np.log2(2 + np.arange(similarity.shape[0] - 12))
    image = similarity[12:, selected]
    standard = lambda a: (a - a.mean()) / max(1e-6, a.std())
    score = 0.5 * standard(image) + 0.5 * standard(original)
    return 12 + np.argsort(-score, kind="stable")[:12]


def main():
    allowed = {
        r["id"]
        for r in pq.read_table(
            "data/full/facets.parquet", columns=["id", "visible"]
        ).to_pylist()
        if r["visible"]
    }
    targets = {
        r["query_id"]: r["target_meme_id"]
        for r in pq.read_table(
            DATA / "queries.parquet", filters=[("split", "=", "dev")]
        ).to_pylist()
    }
    rows = pq.read_table(
        RUN / "ranks.parquet",
        columns=["query_id", "after"],
        filters=[("query_id", "in", list(targets))],
    ).to_pylist()
    assert len(rows) == len(targets) == 3000
    lookup = {
        key: i for i, key in enumerate(json.loads((VISUAL / "ids.json").read_text()))
    }
    matrix = np.load(VISUAL / "vectors.npy", mmap_mode="r")
    assert len(matrix) == len(lookup)
    sample = []
    counts = {"hidden_target": 0, "page_one": 0, "below_40": 0}
    timers = []
    for row in rows:
        goal = targets[row["query_id"]]
        if goal not in allowed:
            counts["hidden_target"] += 1
            continue
        ids = [i for i in row["after"] if i in allowed][:40]
        assert len(ids) == 40
        tic = perf_counter()
        vectors = matrix[[lookup[i] for i in ids]].astype(np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
        sim = vectors @ vectors.T
        opts = proposals(sim)
        alternatives = [followup(sim, i) for i in opts]
        timers.append(1000 * (perf_counter() - tic))
        if goal not in ids:
            counts["below_40"] += 1
        elif ids.index(goal) < 12:
            counts["page_one"] += 1
        else:
            pos = ids.index(goal)
            matches = [pos in a for a in alternatives]
            picked = int(np.argmax(sim[pos, opts]))
            sample.append([pos < 24, matches[picked], np.mean(matches), any(matches)])
    a = np.asarray(sample, float)
    assert len(a) + sum(counts.values()) == 3000
    output = {
        "split": "dev",
        "counts": counts,
        "target_on_visible_positions_13_to_40": len(a),
        "unchanged_page_two_hits": int(a[:, 0].sum()),
        "closest_example_using_target_hits": int(a[:, 1].sum()),
        "uniform_random_example_expected_hits": float(a[:, 2].sum()),
        "hits_if_best_possible_example_chosen": int(a[:, 3].sum()),
        "closest_gains": int((a[:, 1] > a[:, 0]).sum()),
        "closest_losses": int((a[:, 1] < a[:, 0]).sum()),
        "prepare_all_three_ms_p50": float(np.median(timers)),
        "prepare_all_three_ms_p95": float(np.quantile(timers, 0.95)),
        "limits": "The closest example is chosen by true target embedding, impossible at serving. Only targets originally 13..40 eligible. No user actions or relevance judgements collected. CPU time from cached vectors excludes network and rendering.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
