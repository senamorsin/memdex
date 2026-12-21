"""Join evidence-backed tags by ID. Only cleared records enter the public catalogue."""

import json
import math
import re
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/full")
PATH = ROOT / "facets.parquet"
KINDS = ("audience", "templates", "mood")
TAGS = (*KINDS, "adult")
LABEL_KINDS = ("topics", "emotion")
PUBLIC_KINDS = (*KINDS, *LABEL_KINDS, "format")
WORD = re.compile(r"[^\W_]+(?:[-‐‑'’][^\W_]+)*")


def text_format(text):
    """Count OCR words, joining hyphenated words and ignoring punctuation."""
    count = len(WORD.findall(text or ""))
    if not count:
        return "Без распознанного текста"
    if count <= 5:
        return "До 5 слов"
    if count <= 20:
        return "6–20 слов"
    return "Больше 20 слов"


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
    def __init__(self, path, ids, *, cleared=None, aliases=None, age_only=None):
        self.items = {}
        self.groups = defaultdict(list)
        self.by_emotion = None
        self.aliases = {}
        self.age_items = {}
        age_only = age_only or {}
        if path is None:
            # The separate 100-image demonstration has no full-corpus annotations.
            self.items = dict.fromkeys(
                k for k in ids if cleared is None or k in cleared
            )
            self.age_items = {k: {"adult": True} for k in age_only if k in ids}
            return
        rows = keyed(path, ["id", "visible", "review", *TAGS])
        if set(ids) != rows.keys():
            raise ValueError("Tag catalogue and search index differ")
        aliases = aliases or {}
        # A review hold or withdrawal on a duplicate blocks the entire group.
        # Only positive age labels can account for an otherwise hidden row.
        held, marked = set(), set()
        for key, row in rows.items():
            rep = aliases.get(key, key)
            if (
                row["review"]
                or (cleared is not None and key not in cleared and key not in age_only)
                or (row["visible"] is not True and row["adult"] is not True)
                or (row["adult"] is not None and row["adult"] is not True)
            ):
                held.add(rep)
            elif row["adult"] is True or key in age_only:
                marked.add(rep)
        for key, row in rows.items():
            if key in aliases or key in held:
                continue
            if key in marked:
                self.age_items[key] = {k: row[k] for k in KINDS} | {"adult": True}
                continue
            self.items[key] = {k: row[k] for k in TAGS}
            for kind in KINDS:
                for label in row[kind] or []:
                    self.groups[kind, label].append(key)
        self.aliases = {k: v for k, v in aliases.items() if v in self.items}

    def with_age_items(self):
        view = copy(self)
        view.items = {**self.items, **self.age_items}
        view.groups = defaultdict(list, {k: list(v) for k, v in self.groups.items()})
        for key, fields in self.age_items.items():
            for kind in KINDS:
                for label in fields.get(kind) or []:
                    view.groups[kind, label].append(key)
        return view

    def add_labels(self, path, cleared, records):
        """Join optional annotations to exactly the active, approved release."""
        if not path.exists() and not path.is_symlink():
            return
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular labels file")
        columns = pq.read_schema(path).names
        scores = [k + "_score" for k in LABEL_KINDS if k + "_score" in columns]
        rows = keyed(path, ["id", "sha256", *LABEL_KINDS, *scores])
        if rows.keys() != self.items.keys():
            raise ValueError("Labels and public catalogue differ")
        for key, row in rows.items():
            if not row["sha256"] or row["sha256"] != cleared.get(key):
                raise ValueError("Stale labels")
            for name in scores:
                score = row[name]
                if score is None:
                    row[name] = -math.inf
                elif type(score) not in (int, float) or not math.isfinite(score):
                    raise ValueError(f"Invalid {name}")
            for kind in LABEL_KINDS:
                values = row[kind]
                if values is None:
                    continue
                if (
                    not isinstance(values, list)
                    or any(
                        not isinstance(v, str)
                        or not 1 <= len(v) <= 128
                        or v != v.strip()
                        or not v.isprintable()
                        for v in values
                    )
                    or len(values) != len(set(values))
                ):
                    raise ValueError(f"Invalid {kind} labels")
        # Preserve previous labels. Count the same cleaned OCR shown to the user.
        for key, row in rows.items():
            facets = self.items[key] or dict.fromkeys(TAGS)
            form = text_format(records[key].get("ocr_raw"))
            facets["format"] = [form]
            self.groups["format", form].append(key)
            for kind in LABEL_KINDS:
                facets[kind] = row[kind] or []
                for label in facets[kind]:
                    self.groups[kind, label].append(key)
            self.items[key] = facets
        # Stable ties preserve input order. Confidence stays private and only
        # affects browsing its own category, never text or image search.
        for (kind, _), group in self.groups.items():
            score = kind + "_score"
            if score in scores:
                group.sort(key=lambda key: rows[key][score], reverse=True)
        self._index_emotions()

    def _index_emotions(self):
        """Build intersections once, in each tag's established ranking order."""
        self.by_emotion = {}
        for tag, members in self.groups.items():
            groups = defaultdict(list)
            for key in members:
                for emotion in self.items[key]["emotion"]:
                    groups[emotion].append(key)
            self.by_emotion[tag] = groups

    def exclude(self, keys):
        """Remove public representatives and all paths back to them."""
        keys = set(keys)
        if not keys <= self.items.keys():
            raise ValueError("Expected public representatives")
        for key in keys:
            del self.items[key]
        self.aliases = {k: v for k, v in self.aliases.items() if v not in keys}
        for group, members in list(self.groups.items()):
            remaining = [k for k in members if k not in keys]
            if remaining:
                self.groups[group] = remaining
            else:
                del self.groups[group]
        if self.by_emotion is not None:
            self._index_emotions()

    def unique(self, ranked):
        """Retain the first position of a group across the entire result set."""
        keys = (self.aliases.get(k, k) for k in ranked)
        return list(dict.fromkeys(k for k in keys if k in self.items))

    def options(self):
        options = []
        for tag, members in sorted(self.groups.items()):
            kind, label = tag
            option = {"key": kind, "value": label, "count": len(members)}
            if self.by_emotion is not None and kind != "emotion":
                option["emotion_counts"] = {
                    value: len(ids) for value, ids in self.by_emotion[tag].items()
                }
            options.append(option)
        return options

    def page(self, kind, value, page, size, emotion=None):
        if emotion is None:
            ids = self.groups.get((kind, value), [])
        else:
            groups = (self.by_emotion or {}).get((kind, value), {})
            ids = groups.get(emotion, [])
        start = (page - 1) * size
        return ids[start : start + size], len(ids)


if __name__ == "__main__":
    stats = build()
    print({k: v for k, v in stats.items() if k != "visible_labels"})
