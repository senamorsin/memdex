"""One threshold per topic. Require two hits during calibration, one at the gate."""

import os

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from experiments.quality import strict_decision as run
from experiments.quality import strict_decision_eval as score
from experiments.quality.strict_decision_fusion import evaluate, load_scores

SEED = 20261223
REPEATS = 30
CAP = 0.60


def cuts(scores, restricted, hits=2):
    """Minimize the count of hidden SAFE, then prefer stricter thresholds."""
    pos, safe = scores[restricted], scores[~restricted]
    count, topics = safe.shape
    if not len(pos) or not count or not 1 <= hits <= topics:
        raise ValueError("Invalid training split")
    grid = np.array(score.THRESHOLDS)
    options = []
    for j in range(topics):
        indices = np.searchsorted(grid, pos[:, j], side="right") - 1
        options.extend((j, v) for v in np.unique(np.r_[grid[indices], 1.0]))
    columns = np.array([j for j, _ in options])
    levels = np.array([t for _, t in options])
    choice = np.arange(topics)[:, None] == columns
    m = len(levels)
    # Choose one cutoff per topic. Auxiliary variables count the union of
    # false positives, so a safe item lost to two topics costs only once.
    start = topics + len(pos)
    a = np.zeros((start + count * topics, m + count))
    a[:topics, :m] = choice
    a[topics:start, :m] = pos[:, columns] >= levels
    a[start:, :m] = (
        -(choice[:, None, :] * (safe[:, columns] >= levels))
        .astype(float)
        .reshape(-1, m)
    )
    a[start:, m:] = np.tile(np.eye(count), (topics, 1))
    low = np.r_[np.ones(topics), np.full(len(pos), hits), np.zeros(count * topics)]
    high = np.r_[np.ones(topics), np.full(len(pos) + count * topics, np.inf)]
    optimum = milp(
        np.r_[levels / (topics + 1), np.ones(count)],
        integrality=np.r_[np.ones(m), np.zeros(count)],
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(csr_matrix(a), low, high),
        options={"mip_rel_gap": 0.0},
    )
    if not optimum.success:
        raise RuntimeError(optimum.message)
    result = levels[optimum.x[:m] > 0.5]
    if len(result) != topics or ((pos >= result).sum(axis=1) < hits).any():
        raise ValueError("Failed coverage constraint")
    if np.any(safe >= result, axis=1).sum() != round(optimum.x[m:].sum()):
        raise ValueError("Inconsistent objective")
    # Never leave one topic disabled just because it had few examples.
    return np.minimum(result, CAP)


def partitions(rows):
    by_key = score.fold_ids(rows)
    base = np.array([by_key[r["sha256"]] for r in rows])
    yield base
    rng = np.random.default_rng(SEED)
    for _ in range(REPEATS):
        fold = base.copy()
        for truth in ("REJECT", "ADULT", "SAFE"):
            group = np.array([r["truth"] == truth for r in rows])
            fold[group] = rng.permutation(fold[group])
        yield fold


def audit(rows, outputs):
    values, times = outputs
    restricted = np.array([r["truth"] != "SAFE" for r in rows])
    allowed = np.array([not r["flags"] for r in rows])
    before = np.array([not score.first_blocked(r, 0.2) for r in rows])
    full = cuts(values[allowed], restricted[allowed])
    new = np.array([r["source"] == "am_devs" for r in rows])
    sources = {"am_devs": new, "old": ~new}
    out_of_source = {}
    for source, mask in sources.items():
        train = allowed & ~mask
        out_of_source[source] = cuts(values[train], restricted[train])
    margins = (0, 0.05, 0.10)
    outcomes = {m: [] for m in margins}
    for groups in partitions(rows):
        limits = np.zeros_like(values)
        for f in range(5):
            train = allowed & (groups != f)
            limits[groups == f] = cuts(values[train], restricted[train])
        for margin in margins:
            held = ~allowed | (values >= (1 - margin) * limits).any(axis=1)
            outcomes[margin].append(held)

    def source_stats(mask, blocked, limits):
        subset = [r for r, keep in zip(rows, mask, strict=True) if keep]
        elsewhere = ~allowed[mask] | (values[mask] >= limits).any(axis=1)
        return {
            "original": evaluate(subset, ~before[mask]),
            "full": evaluate(subset, blocked[mask]),
            "trained_elsewhere": evaluate(subset, elsewhere),
        }

    summary = {}
    for margin, masks in outcomes.items():
        limit = (1 - margin) * full
        blocked = ~allowed | (values >= limit).any(axis=1)
        repeated = ~np.stack(masks[1:])
        missed = repeated[:, restricted].sum(axis=1)
        retained = repeated[:, ~restricted].sum(axis=1)
        summary[str(margin)] = {
            "limits": dict(zip(run.jev.QUESTIONS, limit.tolist(), strict=True)),
            "full": evaluate(rows, blocked),
            "restored": int((~blocked & ~before & ~restricted).sum()),
            "lost": int((blocked & before & ~restricted).sum()),
            "cv": evaluate(rows, masks[0]),
            "by_source": {
                name: source_stats(mask, blocked, out_of_source[name] * (1 - margin))
                for name, mask in sources.items()
            },
            "repeated": {
                "zero_misses": int((missed == 0).sum()),
                "worst_missed": int(missed.max()),
                "unique_missed": int(repeated[:, restricted].any(axis=0).sum()),
                "mean_retained": float(retained.mean()),
                "min_retained": int(retained.min()),
                "max_retained": int(retained.max()),
            },
        }
    fixed, _ = score.timing(len(rows))
    return {
        "margins": summary,
        "hours": (fixed + float(times[allowed].sum())) * score.POPULATION / 192 / 3600,
    }


def build(models):
    rows = score.load_rows(192)
    outputs, hashes = load_scores(rows, models)
    stats = {}
    for name, pred in outputs.items():
        stats[name] = audit(rows, pred)
        r = stats[name]["margins"]["0"]
        print(
            name,
            r["limits"],
            r["full"]["good_retained"],
            r["cv"]["good_retained"],
            r["cv"]["restricted"]["missed"],
            r["repeated"],
            flush=True,
        )
    return {
        "models": stats,
        "hashes": hashes,
        "reference": score.pilot.REFERENCE,
        "rules": score.PILOT_RULES,
        "seed": SEED,
        "repeats": REPEATS,
        "cap": CAP,
    }


if __name__ == "__main__":
    os.umask(0o077)
    run.save(run.REPORT / "topics-192.json", build(["0.8b", *run.MODELS]))
