"""BM25, cosine via exact dot product, reciprocal rank fusion."""

import json
from collections import defaultdict
from pathlib import Path

import bm25s
import numpy as np

from src.normalize import tokenize


def doc(row, kind):
    if kind == "ocr":
        return row.get("ocr_raw") or ""
    if kind == "desc":
        return " ".join(
            [
                row.get("caption") or "",
                row.get("meaning") or "",
                *(row.get("use_cases") or []),
                *(row.get("tags") or []),
            ]
        ).strip()
    return row.get(kind) or ""


def top(ids, scores, k, positive=False):
    idx = np.argsort(-scores, kind="stable")[:k]
    return [ids[i] for i in idx if not positive or scores[i] > 0]


class Lexical:
    def __init__(self, items, mode):
        self.mode = mode
        self.ids = [key for key, text in items if text.strip()]
        self.model = bm25s.BM25(k1=1.5, b=0.75)
        self.model.index([tokenize(t, mode) for _, t in items if t.strip()], show_progress=False)

    def search(self, q, k=40):
        scores = self.model.get_scores(tokenize(q, self.mode))
        return top(self.ids, scores, k, True)

    def save(self, path):
        self.model.save(str(path), show_progress=False)
        (Path(path) / "map.json").write_text(json.dumps([self.mode, self.ids]))

    @classmethod
    def load(cls, path):
        idx = cls.__new__(cls)
        idx.mode, idx.ids = json.loads((Path(path) / "map.json").read_text())
        idx.model = bm25s.BM25.load(str(path))
        return idx


def rrf(lists, c=10, k=10):
    scores = defaultdict(float)
    for lst in lists:
        for rank, id in enumerate(lst, 1):
            scores[id] += 1 / (c + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]


def dense(ids, mat, vec, k=40):
    return top(ids, mat @ vec, k)


def mix(ocr, description, weight):
    """Convex combination of cosines. No invented OCR vector for blank images."""
    return {i: (1 - weight) * v + weight * ocr.get(i, v) for i, v in description.items()} | {
        i: v for i, v in ocr.items() if i not in description
    }


def join_matrix(ocr, description, weight):
    rows = mix(dict(zip(*ocr)), dict(zip(*description)), weight)
    return list(rows), np.stack(list(rows.values()))
