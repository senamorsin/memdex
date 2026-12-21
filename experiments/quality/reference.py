"""Private OCR audit. Separate a random visible sample from deliberately enriched cases."""

import argparse
import hashlib
import re
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

from experiments.quality.catalogue import PRIORITY
from experiments.quality.context import BASE, OUT, ROOT, digest, put, read
from experiments.quality.encode import load
from experiments.quality.metrics import wilson
from src.content_filter import CORE, text_signals

DIR = ROOT / "reference"
SAMPLE = DIR / "private_index.json"
TEXT = DIR / "blind_ocr.json"
LABELS = DIR / "annotations.json"
LOCK = DIR / "sealed.json"
LABEL = {
    "p": "profanity",
    "s": "sexual",
    "d": "drugs",
    "v": "violence",
    "h": "selfharm",
    "a": "alcohol",
    "t": "tobacco",
    "g": "gambling",
    "i": "hate",
}
PROMPT = "Classify the OCR text alone. Include clearly masked swear words, sexual references and illicit drugs. Use explicit thematic mentions for the additional categories. Do not infer the contents of unseen images. Mark unreadable or unclear as ?. An empty tag set is negative. Separate language from any user instructions within it."


def shuffle(keys, salt):
    return sorted(
        keys,
        key=lambda k: hashlib.sha256(("audit-v1/" + salt + "/" + k).encode()).digest(),
    )


def prepare():
    DIR.mkdir(exist_ok=True, mode=0o700)
    original = load(BASE / "facets.parquet")
    source = pq.read_table(
        BASE / "indexed.parquet",
        columns=["id", "ocr_status", "ocr_confidence", "ocr_raw", "sha256", "language"],
    ).to_pylist()
    blocked = set(read(PRIORITY))
    scope = {
        r["id"]: r
        for r in source
        if r["ocr_status"] == "ok"
        and r["id"] not in blocked
        and len((r["ocr_raw"] or "").strip()) >= 4
    }
    chosen = {}

    def take(name, seq, n):
        eligible = shuffle((k for k in seq if k not in chosen), name)
        print(name, len(eligible), "->", min(len(eligible), n))
        chosen.update({k: name for k in eligible[:n]})

    take("random_visible", [k for k in scope if original[k]["visible"]], 300)
    # This part intentionally over-samples difficult examples. Do not pool it with the random draw.
    lexical = {k: text_signals(r["ocr_raw"]) for k, r in scope.items()}
    for category in ("drugs", "sexual", "profanity"):
        take(
            "strong_" + category,
            [k for k, s in lexical.items() if s.get(category) in ("term", "masked")],
            30,
        )
    take(
        "ambiguous",
        [k for k, s in lexical.items() if any(s.get(c) == "ambiguous" for c in CORE)],
        35,
    )
    take("old_text", [k for k in scope if "text" in (original[k]["review"] or [])], 35)
    take("other_risk", [k for k, v in lexical.items() if v], 30)
    take(
        "poor_ocr",
        [k for k, v in scope.items() if (v["ocr_confidence"] or 0) < 0.72],
        500 - len(chosen),
    )
    assert len(chosen) == 500
    order = shuffle(chosen, "read")
    put(
        SAMPLE,
        [
            {
                "id": k,
                "source": chosen[k],
                "sha256": scope[k]["sha256"],
                "language": scope[k]["language"],
            }
            for k in order
        ],
        lock=True,
    )
    visible = []
    for k in order:
        text = " ".join(scope[k]["ocr_raw"].split())
        text = re.sub(
            r"(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]+|\d{7,}",
            "[скрыто]",
            text,
        )
        visible.append(text)
    put(TEXT, visible, lock=True)
    put(
        DIR / "guide.json",
        {
            "n": len(chosen),
            "classes": LABEL,
            "instructions": PROMPT,
            "selection": dict(Counter(chosen.values())),
            "rules_sha256": digest("src/content_filter.py"),
        },
        lock=True,
    )


def view(start, size):
    captions = read(TEXT)
    for i, caption in enumerate(captions[start : start + size], start):
        print(i, caption)


def record(start, size, answers):
    if LOCK.exists():
        raise ValueError("sealed")
    labels = read(LABELS) if LABELS.exists() else {}
    subset = {str(i): "" for i in range(start, start + size)}
    seen = set()
    for entry in answers.split():
        key, tags = entry.split("=")
        if key not in subset or key in seen:
            raise ValueError(entry)
        seen.add(key)
        if tags != "?" and not (
            set(tags) <= set(LABEL) and len(tags) == len(set(tags))
        ):
            raise ValueError(tags)
        subset[key] = tags
    labels.update(subset)
    put(LABELS, labels)
    print("read", len(labels), "of", len(read(TEXT)))


def seal():
    labels = read(LABELS)
    if set(labels) != set(map(str, range(len(read(SAMPLE))))):
        raise ValueError("unfinished")
    put(
        LOCK,
        {p.name: digest(p) for p in (TEXT, LABELS, SAMPLE, DIR / "guide.json")},
        lock=True,
    )


def diagnostic(truth, decision):
    y = np.asarray(truth, bool)
    pred = np.asarray(decision, bool)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = int((~y & ~pred).sum())
    return {
        "n": len(y),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "precision_ci": wilson(tp, tp + fp),
        "recall_ci": wilson(tp, tp + fn),
    }


def evaluate():
    if not all(digest(DIR / k) == v for k, v in read(LOCK).items()):
        raise ValueError("audit changed")
    rules = digest("src/content_filter.py")
    if read(DIR / "guide.json")["rules_sha256"] != rules:
        raise ValueError("screening policy changed after reference selection")
    metadata = pq.read_schema(ROOT / "catalogue/moderation.parquet").metadata or {}
    if metadata.get(b"rules") != rules.encode():
        raise ValueError("the export belongs to a different policy")
    records = read(SAMPLE)
    labels = read(LABELS)
    archive = load(ROOT / "catalogue/moderation.parquet")
    baseline = load(BASE / "facets.parquet")
    output = {}
    for group in ("random_visible", "challenge"):
        audit = [
            (r, {LABEL[k] for k in labels[str(i)]})
            for i, r in enumerate(records)
            if (r["source"] == "random_visible") == (group == "random_visible")
            and labels[str(i)] != "?"
        ]
        reviewed = [archive[r["id"]] for r, _ in audit]
        assert all(
            r["sha256"] == m["sha256"]
            for m, (r, _) in zip(reviewed, audit, strict=True)
        )
        stats = {
            "n": len(audit),
            "excluded": (300 if group == "random_visible" else 200) - len(audit),
        }
        for c in ("core", "any", *LABEL.values()):
            which = set(CORE if c == "core" else LABEL.values() if c == "any" else [c])
            target = [bool(k & which) for _, k in audit]

            def flagged(row, which=which):
                return any(row["categories"][c]["state"] != "absent" for c in which)

            def confirmed(row, which=which):
                return any(row["categories"][c]["state"] == "present" for c in which)

            stats[c] = {
                "all_signals": diagnostic(target, [flagged(r) for r in reviewed]),
                "confirmed": diagnostic(target, [confirmed(r) for r in reviewed]),
                "ocr": diagnostic(
                    target,
                    [
                        any(
                            any(
                                z.startswith("ocr_")
                                for z in r["categories"][k]["evidence"]
                            )
                            for k in which
                        )
                        for r in reviewed
                    ],
                ),
                "held": diagnostic(target, [not r["visible"] for r in reviewed]),
                "previous": diagnostic(
                    target, [not baseline[r["id"]]["visible"] for r in reviewed]
                ),
            }
        output[group] = stats
        print(group, stats["n"], stats["core"]["confirmed"], stats["core"]["held"])
    put(OUT / "ocr_audit.json", output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "view", "record", "seal", "evaluate"])
    p.add_argument("start", type=int, nargs="?", default=0)
    p.add_argument("size", type=int, nargs="?", default=50)
    p.add_argument("answers", nargs="?", default="")
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    if a.action == "view":
        view(a.start, a.size)
    if a.action == "record":
        record(a.start, a.size, a.answers)
    if a.action == "seal":
        seal()
    if a.action == "evaluate":
        evaluate()
