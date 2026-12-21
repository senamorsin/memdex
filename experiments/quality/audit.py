"""Reconcile each score and answer independently, by image digest and SQLite history."""

import sqlite3
from collections import Counter
from contextlib import closing

import numpy as np
from scipy.stats import fisher_exact, spearmanr
from sklearn.linear_model import LogisticRegression

from experiments.quality.context import (
    AXES,
    DATABASE,
    MANIFEST,
    OUT,
    ROOT,
    SECOND,
    digest,
    put,
    read,
)
from experiments.quality.encode import load
from experiments.quality.evaluate import TEST
from experiments.quality.train import PROTOCOL, TEST_PREDS, TRAIN, verify_freeze
from experiments.quality_rating import IMAGES


def audit():
    config = verify_freeze()
    manifests = [MANIFEST, SECOND] if config["second"] else [MANIFEST]
    manifest = {r["id"]: r for path in manifests for r in read(path)["items"]}
    docs = load(ROOT / "mem/images.parquet")
    if config["second"]:
        docs.update(load(ROOT / "round2/images.parquet"))
    blind = {r["id"]: r["scores"] for r in read(TEST_PREDS)}
    train = read(TRAIN)
    test = read(TEST)
    assert {k for k, r in manifest.items() if r["split"] == "test"} == set(blind)
    spells = {k: [] for k in manifest}
    with closing(
        sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for key, rev, answer, at in db.execute(
            "SELECT id,revision,answer,saved_at FROM votes ORDER BY saved_at"
        ):
            if key in spells:
                spells[key].append((rev, answer, at))
    for split, records in zip(("train", "test"), (train, test), strict=True):
        for rec in records:
            key = rec["id"]
            row = manifest[key]
            assert row["split"] == split
            path = IMAGES / row["filename"]
            assert path.samefile(docs[key]["image_path"])
            assert key == digest(path) == docs[key]["sha256"]
            rev, answer, at = next(t for t in spells[key] if t[0] == rec["revision"])
            k1, k2 = answer.split("_")
            assert rec["funny"] == int(k1 == "fun")
            assert rec["current"] == {"old": 0, "current": 1, "unsure": None}[k2]
            assert rec["both"] == (
                None if k2 == "unsure" else int(answer == "fun_current")
            )
            assert rec["saved_at"] == at
            if split == "test":
                assert rec["scores"] == blind[key]
    # Fit the chosen linear heads again with a separate code path, separate file lookup and
    # class_weight rather than equivalent sample_weight. No tuning or changes are allowed.
    independent = []
    difference = []
    fn = read(PROTOCOL)
    for axis, name in enumerate(config["selected"]):
        if name.startswith("weak_"):
            continue
        samples = [r for r in train if r[AXES[axis]] is not None]

        def x(rows, name=name):
            blocks = []
            for stem, w in fn["profiles"][name].items():
                vectors = []
                for scope in ["mem", "round2"] if config["second"] else ["mem"]:
                    with np.load(
                        ROOT / scope / (stem + ".npz"), allow_pickle=False
                    ) as data:
                        vectors.extend(
                            zip(data["ids"].tolist(), data["X"], strict=True)
                        )
                indexed = dict(vectors)
                blocks.append(
                    np.float32(w**0.5) * np.asarray([indexed[r["id"]] for r in rows])
                )
            return np.hstack(blocks)

        fit = x(samples)
        val = x(test)
        clf = LogisticRegression(
            class_weight="balanced", alpha=0.5, tol=1e-6, max_iter=300
        )
        clf.fit(fit, [r[AXES[axis]] for r in samples])
        score = clf.decision_function(val) / np.std(clf.decision_function(fit))
        true = np.asarray([r["scores"][axis if axis < 2 else 3] for r in test])
        independent.append(float(spearmanr(score, true).statistic))
        difference.append(float(np.max(abs(score - true))))
        print(axis, fit.dtype, independent[-1], difference[-1], score[:4], true[:4])
        assert np.allclose(score, true, atol=0.0002)
    if config["mode"] == "min_axes":
        assert all(r["scores"][2] == min(r["scores"][0], r["scores"][1]) for r in test)
    shifts = {}
    for axis in AXES:
        counts = [
            [sum(r[axis] == v for r in records) for v in (1, 0)]
            for records in (train, test)
        ]
        shifts[axis] = {
            "train_test": counts,
            "fisher_p": float(fisher_exact(counts).pvalue),
        }
    stats = {
        "checked": len(train) + len(test),
        "revisions": dict(Counter(len(s) for s in spells.values())),
        "refit_rho": independent,
        "refit_max_error": difference,
        "rates": shifts,
    }
    put(OUT / "audit.json", stats)
    print(stats)


if __name__ == "__main__":
    audit()
