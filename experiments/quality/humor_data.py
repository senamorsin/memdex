"""Private, read-only reuse of the completed study and the frozen personal baseline."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer

from experiments.quality import humor_prompts, humor_style, team_models
from experiments.quality.adapt import V2
from experiments.quality.after_team import SUMMARY
from experiments.quality.context import BASE, digest, indexed, read
from src import clearance, duplicates

OUT = Path("results/quality_v3")
SNAPSHOT = SUMMARY.with_name("completed.json")
FIELDS = ("ocr", "caption", "meaning", "desc")


def reactions(ids, groups, votes):
    """Retain the rater axis for a separate, optional known-person experiment."""
    idx = {groups[k]: i for i, k in enumerate(ids)}
    unique = defaultdict(set)
    for r in votes:
        unique[groups[r["id"]], r["person"] - 1].add(r["funny"])
    result = np.full((len(ids), 5), np.nan)
    for (group, person), answers in unique.items():
        if len(answers) == 1:
            result[idx[group], person] = next(iter(answers))
    return result


def study():
    state, summary = read(SNAPSHOT), read(SUMMARY)
    if (
        not state["complete"]
        or state["progress"] != [200] * 5
        or state["fingerprint"] != summary["fingerprint"]
        or state["completed_at"] != summary["completed_at"]
    ):
        raise ValueError("Incomplete or wrong study")
    source = BASE / "indexed.parquet"
    table = pq.read_table(duplicates.UNIQUE)
    source_ids = pq.read_table(source, columns=["id", "sha256"]).to_pylist()
    _, groups, _ = duplicates.validate(table, source_ids)
    excluded = {groups[k] for k in state["flagged"]}
    if excluded != {
        r["sha256"]
        for r in table.select(["sha256", "reported"]).to_pylist()
        if r["reported"]
    }:
        raise ValueError("The study exclusions changed")
    votes = [r for r in state["votes"] if groups[r["id"]] not in excluded]
    ids, idx, y, w, _ = team_models._collapse(votes, groups)
    fixed, status = team_models._fixed(ids, groups)
    if status != "ok":
        raise ValueError("Unavailable or overlapping personal model")
    answers = reactions(ids, groups, votes)
    actual = team_models._metrics(y, fixed[idx], w)["auc"]
    reference = summary["evaluation"]
    if (
        len(ids) != reference["groups"]
        or len(y) != reference["n"]
        or not np.isclose(actual, reference["models"]["v2"]["auc"], atol=1e-12, rtol=0)
        or not np.array_equal(answers[np.isfinite(answers)], y)
        or not np.array_equal(np.where(np.isfinite(answers))[0], idx)
    ):
        raise ValueError("Original evaluation cannot be reproduced")
    return ids, answers, fixed


def records(ids):
    from src.watermarks import clean_caption, repeated_marks

    source = BASE / "indexed.parquet"
    allowed = clearance.screened(clearance.overlay("full"), source)
    columns = ["id", "sha256", "image_path", "ocr_raw", "ocr_blocks", "ocr_confidence"]
    raw = pq.read_table(source, columns=columns).to_pylist()
    marks = repeated_marks(raw)
    by_hash = {row["sha256"]: row for row in raw}
    rows = [by_hash[key] for key in ids]
    for row in rows:
        key = row["sha256"]
        if allowed.get(row["id"]) != key or not clearance.matches(
            Path(row["image_path"]), key
        ):
            raise ValueError("Unavailable study item")
        row["ocr_clean"] = clean_caption(row, marks)
    return rows


def weak_prior(views):
    """Transfer the old proxy task of distinguishing collections. No vote targets."""
    from experiments.quality.context import embed
    from experiments.quality.encode import load
    from experiments.quality.expanded import READY
    from experiments.quality.expanded_model import independent, source_model

    pool = load(READY / "images.parquet")
    limits = {"mistral_image": 0.90, "nf4_ocr": 0.94}
    x = {name: embed(READY, name, list(pool)) for name in limits}
    keep, _ = independent(x, views, limits)
    sources = np.array([r["source"] for r in pool.values()])[keep]
    return {
        "source_" + name: source_model(mat[keep], sources).decision_function(
            views[name]
        )
        for name, mat in x.items()
    }


def prepare():
    from experiments.quality.humor_transfer import predictors

    ids, answers, v2 = study()
    rows = records(ids)
    keys = [r["id"] for r in rows]
    views = {
        name: indexed(name, keys).astype(float)
        for name in [
            "mistral_image",
            *(f"{m}_{f}" for m in ("nf4", "bge") for f in FIELDS),
        ]
    }
    for mat in views.values():
        if not np.allclose(np.linalg.norm(mat, axis=1), 1, atol=1e-4):
            raise ValueError("Invalid catalogue vectors")
    current = pq.read_table(V2 / "scores.parquet", columns=["sha256", "current"])
    by_hash = {r["sha256"]: r["current"] for r in current.to_pylist()}
    fixed = {"v2": v2, "current": np.array([by_hash[k] for k in ids])}
    fixed.update(predictors(rows))
    fixed.update(weak_prior(views))
    cues = humor_prompts.similarities(views)
    for name, block in cues.items():
        fixed["prompt_" + name] = block.mean(axis=1)
    compact = humor_style.features(rows)
    compact["prompts"] = np.column_stack(list(cues.values()))
    # Agreement of the literal text, visual description and inferred joke.
    compact["alignment"] = np.column_stack(
        [
            np.sum(views[f"{model}_{a}"] * views[f"{model}_{b}"], axis=1)
            for model in ("nf4", "bge")
            for a, b in (("ocr", "caption"), ("ocr", "meaning"), ("caption", "meaning"))
        ]
    )
    kernels = {name: mat @ mat.T for name, mat in views.items()}
    for kind, sizes in [("char", (2, 4)), ("word", (1, 2))]:
        tokens = HashingVectorizer(analyzer=kind, ngram_range=sizes).transform(
            [r["ocr_clean"] for r in rows]
        )
        kernels[kind] = (tokens @ tokens.T).toarray()
    for block in (fixed, compact, kernels):
        if any(len(x) != len(ids) or not np.isfinite(x).all() for x in block.values()):
            raise ValueError("Invalid study features")
    return answers, fixed, compact, kernels


def stamps():
    return {
        path.name: digest(path)
        for path in (SNAPSHOT, SUMMARY, duplicates.UNIQUE, humor_prompts.FILE)
    }
