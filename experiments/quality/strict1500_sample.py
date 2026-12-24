"""Fresh stratified sample for a fixed two-stage OneJev benchmark."""

import hashlib
import json
import os
from pathlib import Path

from experiments.quality.strict_sample import WORK as OLD
from experiments.quality.strict_sample import collect, sample

WORK = Path("data/private/strict1500")
REPORT = Path("results/strict1500")
SEED = 2312261500


def main():
    os.umask(0o077)
    for folder in (WORK, REPORT):
        folder.mkdir(parents=True, exist_ok=True)
    old = {
        json.loads(s)["sha256"] for s in (OLD / "sample.jsonl").read_text().splitlines()
    }
    groups = collect(Path.home() / "Downloads/am_devs")
    population = {k: len(v) for k, v in groups.items()}
    new = {k: [r for r in v if r["sha256"] not in old] for k, v in groups.items()}
    rows, counts = sample(new, 1500, SEED)
    keys = {r["sha256"] for r in rows}
    assert len(old) == 192 and len(keys) == 1500 and keys.isdisjoint(old)
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    report = {
        "population": population,
        "sample": counts,
        "seed": SEED,
        "sha256": hashlib.sha256(data).hexdigest(),
        "primary": {"small": 0.30, "big": 0.20},
        "secondary": {"small": 0.25, "big": 0.20},
    }
    with (REPORT / "sample.json").open("x") as f:
        json.dump(report, f, indent=2)
    with (WORK / "sample.jsonl").open("xb") as f:
        f.write(data)
    print(report)


if __name__ == "__main__":
    main()
