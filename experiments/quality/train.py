"""Select, fit and seal a blinded study. No evaluation labels are read here."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sklearn
from scipy.stats import spearmanr

from experiments.quality.context import (
    AXES,
    FROZEN,
    MANIFEST,
    OUT,
    SECOND,
    digest,
    labels,
    load_ratings,
    mem_manifests,
    put,
    read,
)
from experiments.quality.metrics import compare
from experiments.quality.model import (
    CANDIDATES,
    CATEGORIES,
    FEATURES,
    FOLDS,
    MARGIN,
    METHODS,
    PROFILES,
    REPEATS,
    SEED,
    WEAK,
    M,
    combine,
    gather,
    head,
    predict,
    predict_oof,
    prepare_weak,
    splits,
)

QUORUM = 7
PARAMS = OUT / "weights.npz"
TEST_PREDS = OUT / "blinded_predictions.json"
TRAIN = OUT / "train.json"
DEVELOPMENT = OUT / "development.json"
PROTOCOL = OUT / "protocol.json"
OOF = OUT / "out_of_fold.npz"


def choose(results, allowed, default):
    eligible = [
        key
        for key, score in results.items()
        if key in allowed
        and score["delta"] >= MARGIN
        and score["better_repeats"] >= QUORUM
    ]
    return max(eligible, key=lambda method: results[method]["utility"], default=default)


def serial_params(params):
    return {
        axis + "/" + k: v
        for axis, entry in zip(AXES, params, strict=True)
        for k, v in entry.items()
    }


def load_params():
    with np.load(PARAMS, allow_pickle=False) as data:
        return [
            {k.split("/")[1]: data[k] for k in data if k.startswith(axis + "/")}
            for axis in AXES
        ]


def active_fields(params):
    return sorted({k for group in params for k in group if k != "bias"})


def verify_freeze():
    if not FROZEN.exists():
        raise ValueError("freeze first")
    frozen = read(FROZEN)
    for path, stamp in frozen["sha256"].items():
        if digest(path) != stamp:
            raise ValueError("Frozen protocol or predictions changed: " + path)
    return frozen


def protocol(paths):
    return {
        "version": 1,
        "estimators": METHODS,
        "candidates": list(CANDIDATES),
        "profiles": PROFILES,
        "defaults": [M, M, M, "min_axes"],
        "weak": WEAK,
        "method": "balanced logistic, alpha=0.5, standard deviation of training margins",
        "utility": "0.7 * ROC AUC + 0.3 * average precision of averaged OOF predictions",
        "min_gain": MARGIN,
        "min_winning_repeats": QUORUM,
        "threshold": 0,
        "threshold_inclusive": True,
        "n_splits": FOLDS,
        "n_repeats": REPEATS,
        "seed": SEED,
        "combined": list(CATEGORIES),
        "primary": "fraction of two yes answers in top 10 vs holdout base rate",
        "secondary": [
            "ROC AUC",
            "average precision",
            "balanced accuracy",
            "confusion matrix",
        ],
        "manifest": {p.name: digest(p) for p in paths},
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
    }


def run(second=False, seal=False):
    if FROZEN.exists():
        verify_freeze()
        print("Already sealed")
        return
    paths = mem_manifests(second)
    if seal:
        put(PROTOCOL, protocol(paths), lock=True)
    train = load_ratings(paths, "train")
    keys = [row["id"] for row in train]
    holdout = [
        row["id"] for p in paths for row in read(p)["items"] if row["split"] == "test"
    ]
    # Audit weak inputs against all study images, including the reserve. No test answers are used.
    study_keys = [row["id"] for p in (MANIFEST, SECOND) for row in read(p)["items"]]
    if set(keys) & set(holdout) or len(set(study_keys)) != len(study_keys):
        raise ValueError("overlap")
    weak, audit = prepare_weak(study_keys)
    data = gather(keys, FEATURES + ["rubric", "text"])
    truth = labels(train)
    folds = splits(truth)
    preds = {}
    print("training", len(keys), "holdout", len(holdout), flush=True)
    for method in METHODS:
        preds[method] = predict_oof(method, data, truth, weak, folds)
    report = {}
    selected = []
    for axis, label in enumerate(AXES):
        valid = {
            name: p[:, :, axis]
            for name, p in preds.items()
            if axis == 0 or name not in WEAK
        }
        metrics = {
            name: compare(truth[:, axis], z, valid[M]) for name, z in valid.items()
        }
        selected.append(choose(metrics, CANDIDATES, M))
        report[label] = metrics
    chosen_oof = [preds[m][:, :, a] for a, m in enumerate(selected)]
    composite = {mode: combine(*chosen_oof, mode) for mode in CATEGORIES}
    joint = {
        name: compare(truth[:, 2], s, composite["min_axes"])
        for name, s in composite.items()
    }
    combo = choose(joint, CATEGORIES, "min_axes")
    diagnostic = []
    for axis in range(3):
        a, b = [preds[k][:, :, axis].mean(0) for k in (M, "mistral_crop")]
        diagnostic.append(
            {
                "rho": float(spearmanr(a, b).statistic),
                "flips": int(((a >= 0) != (b >= 0)).sum()),
                "shared_top10": len(
                    set(np.argsort(-a)[:10]) & set(np.argsort(-b)[:10])
                ),
            }
        )
    result = {
        "selected": selected,
        "mode": combo,
        "n_train": len(keys),
        "n_test": len(holdout),
        "audit": audit,
        "metrics": report,
        "joint": joint,
        "edge_sensitivity": diagnostic,
    }
    print(selected, combo, flush=True)
    for i, k in enumerate(AXES):
        r = report[k][selected[i]] if i < 2 else joint[combo]
        print(
            k,
            {
                key: round(r[key], 3)
                for key in ("auc", "ap", "balanced_accuracy", "top_hits", "positive")
            },
        )
    if not seal:
        put(OUT / ("preview2.json" if second else "preview.json"), result)
        return
    put(DEVELOPMENT, result, lock=True)
    put(TRAIN, train, lock=True)
    params = [head(name, i, data, truth, weak) for i, name in enumerate(selected)]
    np.savez(PARAMS, **serial_params(params))
    held_data = gather(holdout, active_fields(params))
    held = predict(load_params(), held_data, combo)
    assert np.allclose(held, predict(params, held_data, combo), atol=1e-8)
    np.savez(
        OOF,
        ids=keys,
        labels=truth,
        validation=np.array(
            [[int(i in valid) for i in range(len(keys))] for _, valid in folds],
            dtype=bool,
        ),
        **preds,
    )
    put(
        TEST_PREDS,
        [{"id": k, "scores": s} for k, s in zip(holdout, held.tolist(), strict=True)],
        lock=True,
    )
    paths_to_verify = [DEVELOPMENT, TRAIN, TEST_PREDS, PROTOCOL, PARAMS, OOF, *paths]
    scripts = ["train.py", "model.py", "metrics.py", "context.py", "evaluate.py"]
    seal_record = {
        "created": datetime.now(UTC).isoformat(),
        "selected": selected,
        "mode": combo,
        "features": active_fields(params),
        "second": second,
        "n_train": len(keys),
        "n_test": len(holdout),
        "sha256": {
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p): digest(p)
            for p in paths_to_verify
        },
        "sources": {p: digest(Path(__file__).parent / p) for p in scripts},
        "auxiliary_ids_sha256": hashlib.sha256(
            json.dumps(weak["ids"]).encode()
        ).hexdigest(),
    }
    put(FROZEN, seal_record, lock=True)
    verify_freeze()
    print("SEALED", digest(FROZEN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--second", action="store_true")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    run(args.second, args.seal)
