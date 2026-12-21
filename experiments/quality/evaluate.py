"""One-way evaluation of predictions that already exist in the sealed run."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from experiments.quality.context import (
    AXES,
    FROZEN,
    OUT,
    digest,
    labels,
    load_ratings,
    mem_manifests,
    put,
    read,
)
from experiments.quality.metrics import report
from experiments.quality.train import TEST_PREDS, TRAIN, verify_freeze

TEST = OUT / "test.json"
EVALUATION = OUT / "evaluation.json"


def run():
    config = verify_freeze()
    if EVALUATION.exists():
        result = read(EVALUATION)
        if result["test_hash"] != digest(TEST) or result["model_hash"] != digest(
            FROZEN
        ):
            raise ValueError("Run changed")
        return result
    for name, value in config["sources"].items():
        if digest(Path(__file__).parent / name) != value:
            raise ValueError("Code changed before opening test")
    paths = mem_manifests(config["second"])
    train = read(TRAIN)
    if train != load_ratings(paths, "train"):
        raise ValueError("Training votes changed before evaluation")
    scores = {r["id"]: r["scores"] for r in read(TEST_PREDS)}
    assert len(scores) == config["n_test"] and not set(scores) & {
        r["id"] for r in train
    }
    answers = load_ratings(paths, "test")
    y = labels(answers)
    pred = np.asarray([scores[r["id"]] for r in answers])
    result = {
        "opened_at": datetime.now(UTC).isoformat(),
        "model_hash": digest(FROZEN),
        "skips": len(scores) - len(answers),
        "labels": {},
    }
    train_y = labels(train)
    for i, axis in enumerate(AXES):
        valid = train_y[:, i] >= 0
        baseline = int(train_y[valid, i].mean() >= 0.5)
        entry = report(y[:, i], pred[:, i], intervals=True)
        entry["train_majority_prediction"] = baseline
        entry["train_majority_hits"] = int((y[:, i] == baseline).sum())
        result["labels"][axis] = entry
    put(TEST, [{**r, "scores": scores[r["id"]]} for r in answers], lock=True)
    result["test_hash"] = digest(TEST)
    put(EVALUATION, result, lock=True)
    return result


if __name__ == "__main__":
    for axis, stats in run()["labels"].items():
        print(
            axis,
            {k: round(v, 4) for k, v in stats.items() if isinstance(v, (float, int))},
        )
        print(
            "95%",
            {
                k: [round(v, 3) for v in interval]
                for k, interval in stats["ci95"].items()
            },
        )
