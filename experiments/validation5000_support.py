"""Flag model queries whose words lack support in existing OCR and VLM text.

The score is an automatic screening signal, not visual confirmation.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

from src.normalize import lemma

SOURCES = ("ocr_raw", "caption", "meaning", "synthetic_queries")
STOP = {
    "как",
    "это",
    "или",
    "мем",
    "при",
    "для",
    "когда",
    "над",
    "под",
    "где",
    "который",
    "которые",
    "with",
    "the",
    "what",
    "and",
    "for",
    "from",
    "про",
}


def terms(text):
    text = unicodedata.normalize("NFKC", text or "").casefold().replace("ё", "е")
    return {
        lemma(token)
        for token in re.findall(r"[a-zа-я0-9]{3,}", text)
        if lemma(token) not in STOP
    }


def evidence(row):
    matching = set()
    for field in SOURCES:
        value = row.get(field)
        if isinstance(value, list):
            value = " ".join(x for x in value if isinstance(x, str))
        matching |= terms(value)
    return matching


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-support", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.min_support <= 1:
        parser.error("--min-support must be between 0 and 1")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    records = pq.read_table(
        "data/full/indexed.parquet", columns=["id", *SOURCES]
    ).to_pylist()
    by_id = {r["id"]: r for r in records}
    counts = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open(encoding="utf-8") as src,
        args.output.open("w", encoding="utf-8") as dst,
    ):
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok":
                query_terms = terms(row.get("query"))
                matching = evidence(by_id.get(row.get("id"), {}))
                score = (
                    len(query_terms & matching) / len(query_terms)
                    if query_terms
                    else 0.0
                )
                row["support"] = score
                row["support_sources"] = list(SOURCES)
                if score < args.min_support:
                    row["status"] = "unsupported"
            counts[row.get("status", "missing")] = (
                counts.get(row.get("status", "missing"), 0) + 1
            )
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {"threshold": args.min_support, "statuses": counts}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
