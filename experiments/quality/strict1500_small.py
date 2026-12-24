"""Use the original OneJev protocol on the separately frozen 1,500-row sample."""

import hashlib
import json

from experiments.quality import strict_jev
from experiments.quality.strict1500_sample import REPORT, WORK

COUNT = 1500


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    report = json.loads((REPORT / "preprocess.json").read_text())
    sample = json.loads((REPORT / "sample.json").read_text())
    source = WORK / "sample.jsonl"
    processed = WORK / "preprocessed.jsonl"
    if (
        report["rows"] != COUNT
        or report["input_sha256"] != sample["sha256"]
        or digest(source) != report["input_sha256"]
        or digest(processed) != report["output_sha256"]
    ):
        raise ValueError("Invalid 1,500-row sample or preprocessing manifest")
    with source.open() as originals, processed.open() as rows:
        keys = set()
        for before, after in zip(originals, rows, strict=True):
            key = json.loads(before)["sha256"]
            if key != json.loads(after)["sha256"] or key in keys:
                raise ValueError("Missing, duplicated or reordered preprocessed row")
            keys.add(key)
        if len(keys) != COUNT:
            raise ValueError("Incomplete sample")

    # Bind this invocation to the new input and output paths only. Keep the
    # original prediction, checkpoint, validation, timing and report code.
    saved = strict_jev.WORK, strict_jev.REPORT, strict_jev.INPUT
    try:
        strict_jev.WORK, strict_jev.REPORT = WORK, REPORT
        strict_jev.INPUT = report["output_sha256"]
        strict_jev.run("0.8b", "hybrid", 11493, 1024)
    finally:
        strict_jev.WORK, strict_jev.REPORT, strict_jev.INPUT = saved


if __name__ == "__main__":
    run()
