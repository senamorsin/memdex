"""OneJev multimodal readouts before projection. Image/OCR only, no labels."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.quality import strict_decision as run
from experiments.quality import strict_jev as jev

WORK = Path("data/private/fastmod/context")


class Capture:
    def __init__(self, head):
        self.head = head
        self.hidden = []

    def __getattr__(self, key):
        return getattr(self.head, key)

    def __call__(self, hidden):
        self.hidden.append(hidden.detach().clone())
        return self.head(hidden)


def encode(n):
    import onejev
    import torch

    os.umask(0o077)
    WORK.mkdir(exist_ok=True, parents=True)
    records = run.inputs(n)
    before = perf_counter()
    engine = onejev.load(device="hybrid", budget=1024)
    head = Capture(engine.heads["slots"])
    engine.heads["slots"] = head
    start = perf_counter()
    vectors = []
    actual = []
    for i, row in enumerate(records, 1):
        head.hidden.clear()
        actual.append(jev.predict(row, None, engine))
        hidden = torch.cat(head.hidden).reshape(-1, 1024).float().cpu().numpy()
        if hidden.shape[0] != len(jev.QUESTIONS) or not np.isfinite(hidden).all():
            raise ValueError(f"Unexpected readout {hidden.shape}")
        vectors.append(hidden)
        if i in (1, 10, n) or i % 250 == 0:
            print(n, i, round(perf_counter() - start, 2), hidden.shape, flush=True)
    seconds = perf_counter() - start
    # Compare against a separately frozen prediction run, never against labels.
    path = run.SAMPLES[n] / "jev-0.8b.jsonl"
    prev = list(map(json.loads, path.read_bytes().splitlines()))
    if any(
        p["scores"] != pred or p["sha256"] != r["sha256"]
        for p, pred, r in zip(prev, actual, records, strict=True)
    ):
        raise ValueError("Changed predictions on capture")
    dst = WORK / f"{n}.npz"
    np.savez(
        dst,
        sha256=np.asarray([r["sha256"] for r in records]),
        features=np.stack(vectors),
    )
    run.save(
        WORK / f"{n}.json",
        {
            "model": "OneJev1.6-0.8B",
            "input_sha256": run.INPUTS[n],
            "features_sha256": run.digest(dst),
            "init_s": start - before,
            "rows": n,
            "seconds": seconds,
            "score_match": True,
            "questions": jev.QUESTIONS,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int, choices=(192, 1500))
    encode(parser.parse_args().count)
