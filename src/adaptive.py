"""Bound model work per process, with a CPU index over public cards for bursts."""

import math
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from src.facets import PUBLIC_KINDS
from src.normalize import normalize
from src.retrieval import doc

WORDS = re.compile(r"\w+|[^\w\s]")
# The interactive modes used by search.js. Explicit benchmark modes must
# continue to run the requested model or report that it is unavailable.
INTERACTIVE = {"auto", "rrf", "desc", "mistral"}


class RerankUnavailable(RuntimeError):
    """The first stage succeeded but GPU memory is occupied by other work."""


def terms(text):
    for word in set(WORDS.findall(normalize(text))):
        yield word
        if len(word) >= 4:
            yield word[:4] + "*"
            # Shared fragments also match spelling variants and inflections.
            for i in range(len(word) - 2):
                yield "~" + word[i : i + 3]


class FastIndex:
    """Inverted lists of words and character fragments with document frequency."""

    def __init__(self, engine):
        self.ids = list(engine.catalogue.items)
        self.position = {key: i for i, key in enumerate(self.ids)}
        postings = defaultdict(list)
        for i, key in enumerate(self.ids):
            row = engine.records[key]
            facets = engine.catalogue.items[key] or {}
            labels = " ".join(
                s for field in PUBLIC_KINDS for s in facets.get(field) or []
            )
            ocr = set(terms(doc(row, "ocr")))
            desc = set(terms(doc(row, "desc") + " " + labels))
            for term in ocr | desc:
                # Store the field alongside the row number in two low bits.
                postings[term].append(4 * i + (term in ocr) + 2 * (term in desc))
        self.index = {}
        boosts = np.array(
            [
                [0, 0.7, 1, 1.25],  # meaning
                [0, 1, 0.12, 1.05],  # OCR
                [0, 0.12, 1, 1.05],  # scene
            ],
            dtype=np.float32,
        )
        for term, values in postings.items():
            weight = math.log1p(len(self.ids) / (len(values) + 0.5))
            if term.startswith("~"):
                weight *= 0.08
            elif term.endswith("*"):
                weight *= 0.35
            packed = np.asarray(values, dtype=np.int32)
            scores = boosts[:, packed & 3] * weight
            self.index[term] = (weight, packed >> 2, scores)

    def search(self, q, mode, k, allowed=None):
        hits = [self.index[t] for t in sorted(set(terms(q))) if t in self.index]
        if not hits or not self.ids:
            return []
        # Bound work on unusually long input. Prefer specific matches.
        hits = sorted(hits, key=lambda x: -x[0])[:48]
        channel = 1 if mode == "rrf" else 2 if mode in ("mistral", "desc") else 0
        scores = np.bincount(
            np.concatenate([rows for _, rows, _ in hits]),
            weights=np.concatenate([weights[channel] for _, _, weights in hits]),
            minlength=len(self.ids),
        )
        if allowed is not None:
            rows = np.fromiter((self.position[key] for key in allowed), dtype=np.intp)
            rows = rows[scores[rows] > 0]
        else:
            rows = np.flatnonzero(scores > 0)
        if len(rows) > k:
            rows = rows[np.argpartition(-scores[rows], k - 1)[:k]]
        return [self.ids[i] for i in rows[np.lexsort((rows, -scores[rows]))]]


class AdaptiveSearch:
    """Never let an expired inference release a slot until it really exits."""

    def __init__(self, engine, budget_ms=450):
        self.engine = engine
        self.fast = FastIndex(engine)
        self.budget = budget_ms / 1000
        self.slot = threading.BoundedSemaphore(1)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="search")

    def _primary(self, q, mode, k, emotion, shortlist):
        if mode == "auto" and getattr(self.engine, "hybrid", None) is not None:
            allowed = self.engine._eligible(emotion) if emotion is not None else None
            if allowed is not None and not allowed:
                return []
            ranked = self.engine.search_fusion(q, True, allowed, shortlist)
            return self.engine.catalogue.unique(ranked)[:k]
        return self.engine.search(q, mode, k, emotion)

    def search(self, q, mode, k, emotion, arrived):
        if mode not in INTERACTIVE or (
            mode == "mistral" and mode not in self.engine.visual
        ):
            return self.engine.search(q, mode, k, emotion), False
        remaining = self.budget - (time.perf_counter() - arrived)
        if remaining > 0 and self.slot.acquire(blocking=False):
            shortlist = Future()
            try:
                future = self.executor.submit(
                    self._primary, q, mode, k, emotion, shortlist
                )
            except Exception:
                self.slot.release()
                raise
            future.add_done_callback(lambda _: self.slot.release())
            try:
                return future.result(timeout=remaining), False
            except (TimeoutError, RerankUnavailable):
                # The dense stage can finish even when reranking cannot.
                if shortlist.done():
                    return self.engine.catalogue.unique(shortlist.result())[:k], True
        allowed = None if emotion is None else self.engine._eligible(emotion)
        ids = self.fast.search(q, mode, k, allowed)
        return self.engine.catalogue.unique(ids), True

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
