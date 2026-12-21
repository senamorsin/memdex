"""Private frequency review of fired patterns, without returning complete captions."""

from collections import Counter

import pyarrow.parquet as pq

from experiments.quality.context import BASE, OUT, put
from src.content_filter import MAIN, MASKED, MAYBE, normalize_text, variants


def main():
    counts = {}
    for r in pq.read_table(
        BASE / "indexed.parquet", columns=["ocr_raw", "caption", "meaning"]
    ).to_pylist():
        for field in ("ocr_raw", "caption", "meaning"):
            text = normalize_text(r[field])
            hits = set()
            for v in {text, *variants(text)}:
                for source, group in [
                    ("strong", MAIN),
                    ("ambiguous", MAYBE),
                    ("masked", MASKED),
                ]:
                    for category, rx in group.items():
                        for token in rx.finditer(v):
                            hits.add((source + "_" + category, token[0]))
            for cat, k in hits:
                counts.setdefault(cat, Counter())[k] += 1
    put(
        OUT / "word_audit.json",
        {k: dict(v.most_common()) for k, v in sorted(counts.items())},
    )


if __name__ == "__main__":
    main()
