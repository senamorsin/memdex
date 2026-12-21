"""Plan the second round with development-only labels and a fixed test reserve."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.prepare_quality import order
from experiments.quality.context import (
    MANIFEST,
    ROOT,
    SECOND,
    embed,
    labels,
    load_ratings,
    mem_manifests,
    put,
    read,
)
from experiments.quality.encode import load

PROPOSAL = ROOT / "proposal.json"
CHECKS = ROOT / "session2-review.txt"


def propose():
    train = load_ratings(mem_manifests(), "train")
    y = labels(train)
    rows = load(ROOT / "extra/images.parquet")
    original = read(MANIFEST)["items"] + read(MANIFEST.parent / "reserve.json")["items"]
    old = [r["id"] for r in original]
    keys = list(rows)
    unknown = np.ones(len(keys), dtype=bool)
    margins = []
    for field in ("mistral_image", "nf4_ocr"):
        data = embed(ROOT / "mem", field, [r["id"] for r in train])
        pool = embed(ROOT / "extra", field, keys)
        prior = embed(ROOT / "mem", field, old)
        sims = pool @ prior.T
        unknown &= sims.max(1) < (0.90 if field == "mistral_image" else 0.94)
        if field == "mistral_image":
            affinity = pool @ pool.T
            near = sims.max(1)
        for t in (0, 1):
            valid = y[:, t] >= 0
            model = LogisticRegression(
                alpha=0.5, class_weight="balanced", tol=1e-6
            ).fit(data[valid], y[valid, t])
            margins.append(
                model.decision_function(pool)
                / max(model.decision_function(data).std(), 0.01)
            )
    margins = np.column_stack(margins)
    # Low absolute mean margin and disagreement between views are useful for a second pass.
    uncertainty = np.mean(abs(margins.reshape(len(keys), 2, 2).mean(axis=1)), axis=1)
    disagreement = np.mean(abs(margins[:, :2] - margins[:, 2:]), axis=1)
    acquisition = -uncertainty + 0.35 * disagreement
    proposed = []
    for i in range(84):
        if not unknown.any():
            break
        kind = "uncertain" if i % 5 < 3 else "diverse"
        rank = acquisition - near * 0.6 if kind == "uncertain" else -near
        chosen = np.argmax(np.where(unknown, rank, -np.inf))
        key = keys[chosen]
        proposed.append(
            {"id": key, "filename": Path(rows[key]["image_path"]).name, "kind": kind}
        )
        near = np.maximum(near, affinity[chosen])
        unknown &= affinity[chosen] < 0.90
    put(PROPOSAL, proposed, lock=True)
    print(len(proposed), "proposed")


def publish():
    approved = set(CHECKS.read_text().split())
    proposed = read(PROPOSAL)
    if not approved <= {r["id"] for r in proposed}:
        raise ValueError("unknown approved key")
    choices = []
    for kind, n in [("uncertain", 30), ("diverse", 20)]:
        batch = [
            {"id": r["id"], "filename": r["filename"], "split": "train"}
            for r in proposed
            if r["kind"] == kind and r["id"] in approved
        ]
        if len(batch) < n:
            raise ValueError(f"not enough cleared {kind}")
        choices.extend(batch[:n])
    choices += read(MANIFEST.parent / "reserve.json")["items"]
    assert len(choices) == 60 and len({r["id"] for r in choices}) == 60
    assert not {r["id"] for r in read(MANIFEST)["items"]} & {r["id"] for r in choices}
    put(
        SECOND,
        {
            "version": 1,
            "items": sorted(choices, key=lambda r: order(r["id"], "round2")),
        },
        lock=True,
    )
    print("second round ready")


if __name__ == "__main__":
    propose()
    if CHECKS.exists():
        publish()
