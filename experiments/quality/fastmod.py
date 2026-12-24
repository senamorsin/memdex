"""Private grouped, nested evaluation for restricted vs. ordinary memes.

Run with bash experiments/quality/python.sh. No external API or catalogue writes.
"""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import logit

from experiments.quality import strict_decision as run
from experiments.quality import strict_decision_eval as prior
from experiments.quality import strict_jev as jev
from experiments.quality.strict_jev_eval import align, evaluate

WORK = Path("data/private/fastmod")
REPORT = Path("results/fastmod")
SEED = 231226
FEATURES = ("vision", "text", "context", "mistral", "rubert", "prompts")
# Fixed feature scales. No statistics estimated from test features.
RECIPES = {
    "specific": {"meta": 0.35, "prompts": 1.0},
    "specific_visual": {"meta": 0.35, "prompts": 1.0, "mistral": 1.5, "text": 1.5},
    "specific_scores": {"meta": 0.35, "prompts": 1.0, "scores": 1.0},
    "rules_scores": {"meta": 0.45, "scores": 1.0},
    "fast": {"meta": 0.35, "vision": 1.5, "text": 1.5},
    "fast_scores": {"meta": 0.35, "vision": 1.5, "text": 1.5, "scores": 1.0},
    "context": {"meta": 0.35, "context": 3.0, "scores": 0.5},
    "context_text": {"meta": 0.35, "context": 3.0, "scores": 0.5, "text": 1.5},
    "mistral_text": {"meta": 0.35, "mistral": 1.5, "text": 1.5},
    "mistral_scores": {"meta": 0.35, "mistral": 1.5, "text": 1.5, "scores": 1.0},
    "combined": {
        "meta": 0.35,
        "mistral": 1.5,
        "text": 1.5,
        "context": 3.0,
        "scores": 0.5,
    },
    "fast_ru": {"meta": 0.35, "vision": 1.5, "text": 1.5, "rubert": 0.7},
    "context_ru": {
        "meta": 0.35,
        "context": 3.0,
        "scores": 0.5,
        "text": 1.5,
        "rubert": 0.7,
    },
}
LINEAR = {
    "linear_fast": ("vision", "text"),
    "linear_context": ("scores", "context"),
    "linear_mistral": ("mistral", "text"),
    "linear_combined": ("mistral", "text", "context", "scores"),
    "linear_prompts": ("prompts", "text", "mistral"),
}
SCALE = {"context": 12, "text": 2, "vision": 3, "mistral": 2}


def linear_features(parts, names):
    columns = [np.ones(len(parts["meta"])), parts["meta"]]
    for name in names:
        x = parts[name]
        if name in SCALE:
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        columns.append(x * SCALE.get(name, 1))
    return np.column_stack(columns)


def logistic(x, y, train):
    """L2 logistic regression. Solve in at most n dimensions via the Gram matrix."""
    data = x[train]
    w = data.T @ logistic_dual(data @ data.T, y[train])
    if not np.isfinite(w).all():
        raise ValueError("Invalid logistic parameters")
    return w


def logistic_dual(k, labels):
    """Coefficients of a linear model expressed in the training examples."""

    def dual(p):
        weights = (labels - p) / 0.8
        scores = k @ weights
        entropy = p @ np.log(p) + (1 - p) @ np.log1p(-p)
        return entropy + 0.5 * ((labels - p) @ scores), logit(p) - scores

    opt = minimize(
        dual,
        np.full(len(labels), 0.25),
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-10, 1 - 1e-10)] * len(labels),
        options={"maxiter": 1800, "ftol": 1e-11},
    )
    if not opt.success:
        raise ValueError(opt.message)
    return (labels - opt.x) / 0.8


def linear_predict(features, y, train, test):
    return features[test] @ logistic(features, y, train)


def load_feature(n, name, keys):
    root = WORK / name
    arr = root / f"{n}.npz"
    meta = json.loads((root / f"{n}.json").read_bytes())
    if (
        run.digest(arr) != meta.get("features_sha256", meta.get("output_sha256"))
        or meta["input_sha256"] != run.INPUTS[n]
    ):
        raise ValueError(f"{name} cache mismatch")
    with np.load(arr, allow_pickle=False) as data:
        if list(data["sha256"]) != keys:
            raise ValueError("Row order changed")
        X = data["features"].reshape(n, -1).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite features")
    return X, meta


def load(n, include):
    rows = prior.load_rows(n)
    raw = run.inputs(n)
    keys = [r["sha256"] for r in rows]
    folder = run.SAMPLES[n]
    mdir = jev.REPORT if n == 192 else prior.old.REPORT
    cfg = json.loads((mdir / "jev-0.8b.json").read_bytes())
    pred = align(folder / "jev-0.8b.jsonl", rows, cfg["scores_sha256"])
    scores = np.array([[p["scores"][k] for k in jev.QUESTIONS] for p in pred])
    meta = []
    for r, obs in zip(rows, raw, strict=True):
        flags = set(r["flags"])
        ocr = obs["ocr_raw"] or ""
        probs = np.asarray(obs["vision"])
        meta.append(
            [
                bool(flags - {"similar", "ocr", "vision"}),
                "vision" in flags,
                "ocr" in flags,
                "similar" in flags,
                bool(ocr.strip()),
                obs["ocr_confidence"] or 0,
                np.log1p(len(ocr)) / 5,
                sum(c.isdigit() for c in ocr) / max(len(ocr), 1),
                *np.sqrt(probs),
                *np.sqrt(np.sqrt(probs)),
            ]
        )
    # Labels, source and borderline status are never model inputs.
    parts = {
        "meta": np.array(meta),
        "scores": np.column_stack([scores, logit(scores.clip(0.001, 0.999)) * 0.15]),
    }
    info = {"scores": cfg}
    for key in include:
        parts[key], info[key] = load_feature(n, key, keys)
    if "prompts" in parts:
        extra = parts["prompts"]
        parts["prompts"] = np.column_stack(
            [extra, logit(extra.clip(0.001, 0.999)) * 0.15]
        )
    return rows, raw, parts, info


def groups(raw):
    path = prior.old.WORK / "phashes.json"
    if run.digest(path) != prior.old.PHASHES:
        raise ValueError("Invalid perceptual hashes")
    cache = json.loads(path.read_bytes())
    hashes = [cache[r["sha256"]] for r in raw]
    texts = [re.sub(r"[^a-zа-яё0-9]", "", (r["ocr_raw"] or "").lower()) for r in raw]
    parent = list(range(len(raw)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, h in enumerate(hashes):
        for j in range(i):
            if (h ^ hashes[j]).bit_count() <= 8 or (
                len(texts[i]) >= 16 and texts[i] == texts[j]
            ):
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(raw))])


def splits(truth, group, ix, nfolds, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(nfolds, shuffle=True, random_state=seed)
    for a, b in cv.split(ix, truth[ix], group[ix]):
        if not set(group[ix[a]]).isdisjoint(group[ix[b]]):
            raise ValueError("Group leakage")
        yield ix[a], ix[b]


def gram(x, name):
    """Fixed additive kernel. Each value depends only on the two examples."""
    x = np.asarray(x, dtype=np.float32)
    if name not in ("scores", "meta", "rubert", "prompts"):
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    g = (x @ x.T).astype(float)
    diagonal = g.diagonal()
    dist = np.maximum(0, (diagonal[:, None] + diagonal[None, :]) - 2 * g)
    scale = {"scores": 2, "meta": 0.5, "context": 12, "rubert": 1, "text": 2.5}.get(
        name, 1.0
    )
    return 0.5 * scale * g + 0.5 * np.exp(-scale * dist)


def fit_predict(kernel, y, train, test):
    """Kernel ridge with intercept. A ranking score, not a calibrated probability."""
    k = kernel[np.ix_(train, train)]
    k.flat[:: len(train) + 1] += 1.0
    v = solve(
        k,
        np.column_stack([y[train], np.ones(len(train))]),
        assume_a="pos",
        check_finite=False,
    )
    intercept = v[:, 0].sum() / v[:, 1].sum()
    return kernel[np.ix_(test, train)] @ (v[:, 0] - intercept * v[:, 1]) + intercept


def thresholds(risk, truth, veto):
    """Choose thresholds solely on inner held-out predictions, grouping score ties."""
    y = truth != "SAFE"
    order = np.argsort(-risk, kind="stable")
    last = np.r_[np.diff(risk[order]) != 0, True]
    cuts = risk[order][last]
    hits = y[order].cumsum()[last]
    predicted = np.arange(1, len(y) + 1)[last]
    precision = hits / predicted
    best = cuts[np.argmax(2 * hits / (predicted + y.sum()))]
    high = cuts[precision >= 0.85]
    result = {
        "f1": float(best),
        "review_high": max(float(best), float(high[-1]) if len(high) else 1e9),
    }
    # Restricted means REJECT or ADULT. These two modes allocate a *shared*
    # error budget, unlike r97/r98 which constrain each class independently.
    remaining = np.sort(risk[y & ~veto])
    for mode, goal in (("joint97", 0.97), ("joint98", 0.98)):
        allowed = int(np.floor((1 - goal) * y.sum() + 1e-9))
        result[mode] = float(remaining[allowed]) if allowed < len(remaining) else 1e9
    counts = predicted + veto.sum() - veto[order].cumsum()[last]
    already_held = veto & y
    correct = hits + already_held.sum() - already_held[order].cumsum()[last]
    result["f1_rules"] = float(cuts[np.argmax(2 * correct / (counts + y.sum()))])
    for label, goal in (("r97", 0.97), ("r98", 0.98), ("r99", 0.99)):
        bounds = []
        for cat in ("REJECT", "ADULT"):
            subset = truth == cat
            free = np.sort(risk[subset & ~veto])
            misses = int(np.floor((1 - goal) * subset.sum() + 1e-9))
            if len(free) > misses:
                bounds.append(free[misses])
        result[label] = float(min(bounds, default=1e9))
    return result


def crossfit(
    kernel,
    truth,
    group,
    veto,
    seed=SEED,
    predict=fit_predict,
    *,
    thematic=None,
    calibrate=None,
):
    y = (truth != "SAFE").astype(float)
    n = len(truth)
    raw = np.full(n, np.nan)
    cuts = []
    assignments = np.full(n, -1)
    for f, (train, test) in enumerate(splits(truth, group, np.arange(n), 5, seed)):
        inner = np.full(n, np.nan)
        for a, b in splits(truth, group, train, 4, seed + f + 1):
            inner[b] = predict(kernel, y, a, b)
        if not np.all(np.isfinite(inner[train])):
            raise ValueError("Incomplete inner split")
        current = (calibrate or thresholds)(inner[train], truth[train], veto[train])
        if thematic is not None:
            alt = thresholds(inner[train], truth[train], thematic[train])
            for name in ("r97", "r98", "f1_rules"):
                current["soft_" + name] = alt[name]
        cuts.append(current)
        raw[test] = predict(kernel, y, train, test)
        assignments[test] = f
    if not np.all(np.isfinite(raw)) or np.any(assignments < 0):
        raise ValueError("Incomplete out-of-fold predictions")
    decisions = {}
    for mode in cuts[0]:
        cutoff = np.array([r[mode] for r in cuts])[assignments]
        decisions[mode] = raw >= cutoff
        if mode.startswith("soft_"):
            decisions[mode] |= thematic
        elif mode not in {"f1", "review_high"}:
            decisions[mode] |= veto
    return raw, decisions, cuts, assignments


def stats(rows, mask):
    values = evaluate(rows, mask.tolist())
    tp = values["restricted"]["positives"] - values["restricted"]["missed"]
    passed = len(rows) - values["blocked"]
    return dict(
        values,
        f1=2 * tp / max(1, values["blocked"] + values["restricted"]["positives"]),
        passed=passed,
        pass_precision=values["good_retained"] / passed if passed else None,
    )


def benchmark(n, include):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows, raw, parts, info = load(n, include)
    truth = np.array([r["truth"] for r in rows])
    y = truth != "SAFE"
    group = groups(raw)
    veto = np.array([bool(r["flags"]) for r in rows])
    thematic = np.array(
        [bool(set(r["flags"]) - {"ocr", "vision", "similar"}) for r in rows]
    )
    if any(
        r["ocr_status"] not in {"ok", "no_text"} or r["vision_status"] != "ok"
        for r in raw
    ):
        raise ValueError("Check technical failures before evaluating soft signals")
    new = np.array([r["source"] == "am_devs" for r in rows])
    scores = parts["scores"][:, :6].max(axis=1)
    kernels = {key: gram(x, key) for key, x in parts.items()}
    fixed = prior.timing(n)[0]
    results = {
        "n": n,
        "seed": SEED,
        "groups": len(np.unique(group)),
        "fixed_seconds": fixed,
        "features": info,
        "rules": stats(rows, veto),
        "thematic": stats(rows, thematic),
        "technical_only": Counter(truth[veto & ~thematic].tolist()),
        "baseline": stats(rows, veto | (scores >= 0.20)),
        "models": {},
    }
    private = {"sha256": np.asarray([r["sha256"] for r in rows])}
    recipes = {
        **RECIPES,
        **{k: dict.fromkeys((*v, "meta"), 1.0) for k, v in LINEAR.items()},
    }
    for name, spec in recipes.items():
        if not spec.keys() <= parts.keys():
            continue
        timer = perf_counter()
        if name in LINEAR:
            x = linear_features(parts, LINEAR[name])
            risk, masks, cuts, folds = crossfit(
                x, truth, group, veto, predict=linear_predict, thematic=thematic
            )
        else:
            kernel = sum(weight * kernels[k] for k, weight in spec.items())
            risk, masks, cuts, folds = crossfit(
                kernel, truth, group, veto, thematic=thematic
            )
        cv_s = perf_counter() - timer
        private["folds"] = folds
        private[name] = risk
        costs = [
            info[k]["seconds"]
            for k in spec
            if k != "meta" and not (k == "scores" and "context" in spec)
        ]
        modes = {}
        for mode, mask in masks.items():
            r = stats(rows, mask)
            r["missed_by_topic"] = Counter(
                row["topic"]
                for row, hold in zip(rows, mask, strict=True)
                if not hold and row["truth"] != "SAFE"
            )
            r["missed_unambiguous"] = sum(
                1
                for row, hold in zip(rows, mask, strict=True)
                if not hold and row["truth"] != "SAFE" and not row["borderline"]
            )
            for label, sub in (("am_devs", new), ("old", ~new)):
                r[label] = stats(
                    [v for v, flag in zip(rows, sub, strict=True) if flag], mask[sub]
                )
            modes[mode] = r
            private[name + "_" + mode] = mask
        sure = masks["review_high"] & masks["r98"]
        review = masks["r98"] & ~sure
        results["models"][name] = {
            "recipe": spec,
            "modes": modes,
            "cv_s": cv_s,
            "average_precision": float(average_precision_score(y, risk)),
            "auc": float(roc_auc_score(y, risk)),
            "cuts": cuts,
            "feature_s": sum(costs),
            "projected_hours": (fixed + sum(costs)) * prior.POPULATION / n / 3600,
            "triage": {
                "review": int(review.sum()),
                "review_distribution": Counter(truth[review].tolist()),
                "auto_hold": stats(rows, sure),
            },
        }
        print(
            name,
            round(results["models"][name]["auc"], 3),
            *(
                f"{key} P={v['precision'] or 0:.3f} R={v['restricted']['recall']:.3f} F1={v['f1']:.3f} kept={v['good_retained']}"
                for key, v in modes.items()
                if key in {"f1", "r97", "joint97"}
            ),
            flush=True,
        )
    target = WORK / f"oof-{n}.npz"
    with target.with_suffix(".partial").open("wb") as stream:
        np.savez(stream, **private)
    target.with_suffix(".partial").replace(target)
    results["oof_sha256"] = run.digest(target)
    run.save(REPORT / f"benchmark-{n}.json", results)
    return results


if __name__ == "__main__":
    os.umask(0o077)
    REPORT.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=[192, 1500])
    parser.add_argument(
        "--features", nargs="+", choices=FEATURES, default=list(FEATURES)
    )
    args = parser.parse_args()
    benchmark(args.n, args.features)
