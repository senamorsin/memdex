"""Generate optional, ID-bound catalogue facets from reviewed groups, OCR and image vectors."""

import os
import re
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality import meme_anchors
from experiments.quality.context import put
from experiments.quality.meme_clusters import OUT, catalogue, checked, fingerprint
from experiments.quality.meme_vocab import (
    EMOTIONS,
    EXAMPLES,
    REACTION_REVIEW,
    REACTIONS,
    REVIEW,
    REVIEWED,
    SHOWCASE,
    TOPICS,
    WORDS,
)
from src.final_catalogue import CURRENT
from src.normalize import normalize


def standard(a):
    return (a - a.mean(axis=0)) / np.maximum(a.std(axis=0), 1e-8)


def relative(a):
    return standard(a - a.mean(axis=1, keepdims=True))


def patterns(words):
    return {
        name: re.compile(
            r"\b(?:" + "|".join(words[name].replace("$", r"\b").split()) + ")"
        )
        for name in words
    }


SUBJECTS = patterns(WORDS)
FEELINGS = patterns(REACTIONS)


def lexical(text):
    text = normalize(text)
    topics = [name for name, regex in SUBJECTS.items() if regex.search(text)]
    reactions = []
    for name, regex in FEELINGS.items():
        match = regex.search(text)
        if match and not re.search(
            r"\b(?:не|нет|без|никогда не|not|never)\s+$", text[: match.start()]
        ):
            reactions.append(name)
    if re.search(r"\b(?:хочу спать|нет сил|не выспал\w*|need sleep)\b", text):
        reactions.append("Усталость")
    if re.search(r"\b(?:не понимаю|что происходит|что за фигня|в смысле)\b", text):
        reactions.append("Недоумение")
    return topics, list(dict.fromkeys(reactions))


def reviewed_reactions(rows, score):
    candidates = []
    for i in range(len(EMOTIONS)):
        idx = np.flatnonzero(score.argmax(axis=1) == i)
        candidates.append(idx[np.argsort(-score[idx, i])][:16].tolist())
    if fingerprint(rows, candidates) != REACTION_REVIEW:
        raise ValueError(
            "Reaction candidates changed. Review the new top examples first."
        )
    return {
        key: name if j in EXAMPLES[name] else None
        for name, ids in zip(EMOTIONS, candidates, strict=True)
        for j, key in enumerate(ids)
    }


def subjects(rows, clusters, raw):
    if fingerprint(rows, clusters) != REVIEW:
        raise ValueError("Review clusters before assigning subjects")
    n = len(TOPICS)
    scores = relative(np.column_stack([raw[:, :n], raw[:, n + len(EMOTIONS) :]]))[:, :n]
    # Only propagate a reviewed group topic to members with individual evidence.
    # Give central examples more weight than peripheral members.
    for j, name in enumerate(TOPICS):
        for group in REVIEWED[name]:
            ids = clusters[group]
            scores[ids, j] += np.linspace(1.55, 0.55, len(ids))
    return scores


def local_support(x, clusters, predictions):
    """Check eight nearest *other* members inside each reviewed partition."""
    support = np.zeros(len(x), dtype=np.float32)
    for group in clusters:
        if len(group) < 2:
            continue
        features = x[group]
        sim = features @ features.T
        np.fill_diagonal(sim, -np.inf)
        neighbors = np.argsort(-sim, axis=1, kind="stable")[:, : min(8, len(group) - 1)]
        local = predictions[group]
        support[group] = (local[neighbors] == local[:, None]).mean(axis=1)
    return support


def make(rows, x, clusters, moods):
    raw = x @ np.load(meme_anchors.path()).T
    t = subjects(rows, clusters, raw)
    n, m = len(TOPICS), len(EMOTIONS)
    e = 0.65 * relative(raw[:, n:])[:, :m] + 0.35 * standard(raw[:, n : n + m])
    examples = reviewed_reactions(rows, e)
    topic_support = local_support(x, clusters, t.argmax(axis=1))
    emotion_support = local_support(x, clusters, e.argmax(axis=1))
    topic_names = list(TOPICS)
    emotion_names = list(EMOTIONS)
    result = []
    for i, row in enumerate(rows):
        words, feelings = lexical(row["ocr_raw"])
        ti = int(t[i].argmax())
        topic = topic_names[ti]
        ts = float(t[i, ti]) + 0.9 * float(topic_support[i])
        if i in SHOWCASE:
            words = SHOWCASE[i]
            ts = 8.0
        elif ts >= 3.15 or topic in words:
            words = [topic] + [w for w in words if w != topic]
        else:
            ts = 1.0
        ei = int(e[i].argmax())
        name = emotion_names[ei]
        es = float(e[i, ei]) + 0.8 * float(emotion_support[i])
        prior = [m for m in moods.get(row["id"], []) if m in EMOTIONS]
        # Ambiguous reactions are optional. A reviewed exemplar ranks above
        # an inferred match. Avoid assigning one emotion to an entire template.
        if i in examples:
            name = examples[i]
            es += 10
        elif prior:
            # Keep existing, independently supported mood tags discoverable.
            name = name if name in prior else prior[0]
            es = 2.6 + 0.45 * float(e[i, emotion_names.index(name)])
        elif len(feelings) == 1:
            name = feelings[0]
            es = 2.3 + 0.45 * float(e[i, emotion_names.index(name)])
        elif es < 3.15 or (feelings and name not in feelings):
            name = None
        result.append(
            {
                "id": row["id"],
                "sha256": row["sha256"],
                "topics": words[:2],
                "topics_score": ts if words else None,
                "emotion": [name] if name else [],
                "emotion_score": es if name else None,
            }
        )
    return result


def main():
    os.umask(0o077)
    rows, x = catalogue()
    facets = pq.read_table(
        "data/full/facets.parquet", columns=["id", "templates", "audience", "mood"]
    ).to_pylist()
    labels = make(
        rows, x, checked(rows), {r["id"]: r["mood"] for r in facets if r["mood"]}
    )
    old = {r["id"] for r in facets if r["templates"] or r["audience"] or r["mood"]}
    summary = {
        "total": len(labels),
        "topic": sum(bool(r["topics"]) for r in labels),
        "reaction": sum(bool(r["emotion"]) for r in labels),
        "tagged_excluding_format": sum(
            bool(r["topics"] or r["emotion"] or r["id"] in old) for r in labels
        ),
        "counts": {
            k: dict(Counter(v for r in labels for v in r[k]).most_common())
            for k in ("topics", "emotion")
        },
    }
    put(OUT / "summary.json", summary)
    print(summary)
    dest = CURRENT / "labels.parquet"
    tmp = dest.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(labels), tmp, compression="zstd")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
