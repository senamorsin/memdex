"""Join evidence-backed tags by ID. Only cleared records enter the public catalogue."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/full")
PATH = ROOT / "facets.parquet"
KINDS = ("audience", "templates", "mood")
TAGS = (*KINDS, "adult")


def keyed(path, columns=None):
    rows = pq.read_table(path, columns=columns).to_pylist()
    index = {x["id"]: x for x in rows}
    if not rows or len(index) != len(rows) or None in index:
        raise ValueError(f"Invalid record IDs in {path}")
    return index


def build(root=ROOT):
    source = keyed(root / "indexed.parquet", ["id", "sha256"])
    parts = [
        keyed(root / name)
        for name in ("audience_mood.parquet", "templates.parquet", "moderation.parquet")
    ]
    if any(table.keys() != source.keys() for table in parts):
        raise ValueError("Annotation IDs differ from the index")
    result = []
    for key, base in source.items():
        row = dict(base)
        for part in parts:
            row.update(part[key])
        for kind in KINDS:
            tags = row[kind]
            if tags is None:
                continue
            if (
                not tags
                or any(not v or not v.strip() for v in tags)
                or len(set(tags)) != len(tags)
                or not row[("template" if kind == "templates" else kind) + "_evidence"]
            ):
                raise ValueError(f"Invalid or unsupported {kind} for {key}")
        if row["adult"] is not None and (
            row["adult"] is not True or not row["adult_evidence"]
        ):
            raise ValueError("An age label requires positive evidence")
        row["visible"] = row["adult"] is None and not row["review"]
        result.append(row)

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("sha256", pa.string()),
            *((k, pa.list_(pa.string())) for k in KINDS),
            ("adult", pa.bool_()),
            ("visible", pa.bool_()),
            ("review", pa.list_(pa.string())),
            *(
                (k + "_evidence", pa.string())
                for k in ("audience", "template", "mood", "adult")
            ),
        ]
    )
    table = pa.Table.from_pylist(result, schema=schema)
    target = root / PATH.name
    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    stats = {
        "total": len(result),
        "visible": sum(r["visible"] for r in result),
        "review": sum(bool(r["review"]) for r in result),
        "tagged": sum(any(r[k] for k in TAGS) for r in result),
        "coverage": {k: sum(bool(r[k]) for r in result) for k in TAGS},
        "visible_labels": {
            k: dict(
                Counter(
                    v for r in result if r["visible"] for v in r[k] or []
                ).most_common()
            )
            for k in KINDS
        },
    }
    target.with_suffix(".json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    return stats


class Catalogue:
    def __init__(self, path, ids):
        self.items = {}
        self.groups = defaultdict(list)
        if path is None:
            # The separate 100-image demonstration has no full-corpus annotations.
            self.items = dict.fromkeys(ids)
            return
        rows = keyed(path, ["id", "visible", "review", *TAGS])
        if set(ids) != rows.keys():
            raise ValueError("Tag catalogue and search index differ")
        for key, row in rows.items():
            if row["visible"] is not True or row["adult"] is not None or row["review"]:
                continue
            self.items[key] = {k: row[k] for k in TAGS}
            for kind in KINDS:
                for label in row[kind] or []:
                    self.groups[kind, label].append(key)

    def options(self):
        return [
            {"key": key, "value": label, "count": len(ids)}
            for (key, label), ids in sorted(self.groups.items())
        ]

    def page(self, kind, value, page, size):
        ids = self.groups.get((kind, value), [])
        start = (page - 1) * size
        return ids[start : start + size], len(ids)


if __name__ == "__main__":
    stats = build()
    print({k: v for k, v in stats.items() if k != "visible_labels"})
