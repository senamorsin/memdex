"""Per-request personalization over the current catalogue's single related index."""

import math
import re
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

MAX_PROFILE = 200
PREFIX = 20
POOL = 100
QUOTED = re.compile(r'"[^"]+"|«[^»]+»|“[^”]+”|„[^“]+“|‘[^’]+’' + r"|'[^']+'")


def exact_search(query, mode):
    return mode in {"rrf", "ocr", "bm25"} or bool(QUOTED.search(query))


@dataclass(frozen=True)
class Profile:
    excluded: frozenset[str]
    ids: tuple[str, ...]
    weights: np.ndarray
    vector: np.ndarray | None

    @property
    def used(self):
        return len(self.ids)


def _mean(units, weights):
    total = np.einsum("i,ij->j", weights, units)
    length = np.linalg.norm(total)
    if length <= 1e-6 * weights.sum():
        return None
    return total / length


def _clusters(units, weights, count):
    """Spherical k-means with deterministic farthest-first seeds, newest first."""
    seeds = [units[0]]
    similarity = units @ seeds[0]
    while len(seeds) < min(count, len(units)):
        index = int(np.argmin(similarity))
        if similarity[index] > 1 - 1e-6:
            break
        seeds.append(units[index])
        similarity = np.maximum(similarity, units @ units[index])
    centers = np.stack(seeds)
    previous = None
    for _ in range(20):
        groups = np.argmax(units @ centers.T, axis=1)
        if np.array_equal(groups, previous):
            break
        previous = groups
        for i in range(len(centers)):
            mask = groups == i
            mean = _mean(units[mask], weights[mask])
            if mean is not None:
                centers[i] = mean
    return centers


def _ranks(values):
    """Unit ranks, with mean positions for ties and no bonus for a flat signal."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(counts) <= 1:
        return None
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse] / (len(values) - 1)


def _mmr(units, relevance, diversity, k, *, near_saved=None):
    """Greedy MMR over a bounded pool. Ties keep the original candidate order."""
    if not 0 <= diversity <= 1:
        raise ValueError("MMR weight must be in [0, 1]")
    size = min(k, len(units))
    if size < 2 or diversity == 1:
        return np.arange(size)
    similarity = (np.clip(units @ units.T, -1, 1) + 1) / 2
    best = np.zeros(len(units), dtype=np.float32)
    if near_saved is not None:
        np.maximum(best, near_saved, out=best)
    order = [0]
    while len(order) < size:
        np.maximum(best, similarity[order[-1]], out=best)
        scores = diversity * relevance - (1 - diversity) * best
        scores[order] = -np.inf
        order.append(int(np.argmax(scores)))
    return np.asarray(order)


class Personalizer:
    """Immutable public index. No user history or profile is shared between calls."""

    def __init__(self, ids, vectors, items, aliases=None):
        self.items = items
        self.aliases = aliases or {}
        self.ids = ids
        self.vectors = np.asarray(vectors)
        if (
            self.vectors.ndim != 2
            or len(ids) != len(vectors)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Expected one vector per unique ID")
        # Retain the serving mmap, storing only one scalar per row for normalization.
        norms = np.sqrt(
            np.einsum(
                "ij,ij->i",
                self.vectors,
                self.vectors,
                dtype=np.float32,
                casting="unsafe",
            )
        )
        valid = np.isfinite(norms) & (norms > 1e-8)
        self.position = {
            key: i
            for i, key in enumerate(ids)
            if valid[i] and key in items and key not in self.aliases
        }
        self.scale = np.zeros(len(ids), dtype=np.float32)
        idx = list(self.position.values())
        self.scale[idx] = 1 / norms[idx]
        self.topics = Counter(t for key in items for t in self._topics(key))

    def _topics(self, key):
        return (self.items[key] or {}).get("topics") or ()

    def _units(self, ids):
        indices = [self.position[key] for key in ids]
        return self.vectors[indices] * self.scale[indices, None]

    def _visible(self, ids):
        keys = (self.aliases.get(k, k) for k in ids)
        return list(dict.fromkeys(k for k in keys if k in self.items))

    def profile(self, saved, times=None, *, now=None, baseline=False):
        """Use all visible saves for exclusions, the latest 200 usable ones for scoring."""
        keys = self._visible(saved)
        excluded = frozenset(keys)
        ids = tuple(key for key in keys if key in self.position)[:MAX_PROFILE]
        weights = np.ones(len(ids), dtype=np.float32)
        if not ids:
            return Profile(excluded, ids, weights, None)
        if not baseline:
            stamps = {}
            for key, stamp in (times or {}).items():
                key = self.aliases.get(key, key)
                if key in excluded and stamp is not None and math.isfinite(stamp):
                    stamps[key] = max(stamp, stamps.get(key, 0))
            if all(key in stamps for key in ids):
                now = time.time() if now is None else now
                age = np.maximum(0, now - np.array([stamps[key] for key in ids]))
                weights[:] = 0.2 + 0.8 * np.exp2(-age / (30 * 86400))
            else:
                # Do not invent dates for legacy or imported favorites.
                weights[:] = np.exp2(-np.arange(len(ids)) / 30)
        vector = _mean(self._units(ids), weights)
        return Profile(excluded, ids, weights, vector)

    def _category_ranks(self, ids, profile):
        saved = Counter(t for key in profile.ids for t in self._topics(key))
        bonus = {}
        for label, count in saved.items():
            prior = self.topics[label] / len(self.items)
            posterior = (count + 20 * prior) / (profile.used + 20)
            bonus[label] = max(0, math.log(posterior / prior))
        values = []
        for key in ids:
            labels = self._topics(key)
            values.append(sum(bonus.get(t, 0) for t in labels) / max(1, len(labels)))
        return _ranks(values)

    def personal(
        self, candidates, profile, *, weight=0.1, categories=False, keep_first=False
    ):
        """Only permute the first twenty results. The HTTP API caps weight at 10%."""
        if not 0 <= weight <= 1:
            raise ValueError("Profile weight must be in [0, 1]")
        ids = self._visible(candidates)
        head = ids[:PREFIX]
        if len(head) < 2 or profile.vector is None or weight == 0:
            return ids
        if not all(key in self.position for key in head):
            return ids
        rank = np.linspace(1.0, 0.0, len(head))
        score = rank.copy()
        gain = -weight * math.expm1(-profile.used / 15)
        preference = _ranks(self._units(head) @ profile.vector)
        if preference is not None:
            score += gain * (0.8 if categories else 1.0) * (preference - rank)
        if categories:
            topics = self._category_ranks(head, profile)
            if topics is not None:
                score += gain * 0.2 * (topics - rank)
        if keep_first:
            score[0] = np.inf
        return [head[i] for i in np.argsort(-score, kind="stable")] + ids[PREFIX:]

    def discover(self, candidates, profile, *, diversity=0.8, copy_threshold=None):
        """Exclude all saved IDs before computing ranks for the discovery control."""
        ids = [key for key in self._visible(candidates) if key not in profile.excluded]
        pool = ids[:POOL]
        if (
            diversity == 1
            or len(pool) < 2
            or not all(key in self.position for key in pool)
        ):
            return ids
        units = self._units(pool)
        near_saved = None
        if copy_threshold is not None and profile.used:
            # Optional offline experiment. Only a near-copy of a particular
            # saved image may be demoted, never a match to the whole profile.
            if not 0 <= copy_threshold <= 1:
                raise ValueError("Copy threshold must be in [0, 1]")
            similarity = np.clip(
                (units @ self._units(profile.ids).T).max(axis=1), -1, 1
            )
            near_saved = np.where(similarity > copy_threshold, (similarity + 1) / 2, 0)
        order = _mmr(
            units,
            np.linspace(1.0, 0.0, len(pool)),
            diversity,
            len(pool),
            near_saved=near_saved,
        )
        return [pool[i] for i in order] + ids[POOL:]

    def feed(self, profile, *, k=100, allowed=None, diversity=0.8, centers=1):
        """Score the catalogue, then diversify only a shortlist of public candidates."""
        if not 1 <= centers <= 5 or not 1 <= k <= POOL:
            raise ValueError("Expected 1–5 centers and a page of 1–100 results")
        if not profile.used or (profile.vector is None and centers == 1):
            return []
        if centers == 1:
            scores = self.vectors @ profile.vector
        else:
            means = _clusters(self._units(profile.ids), profile.weights, centers)
            scores = (self.vectors @ means.T).max(axis=1)
        scores *= self.scale
        scores[self.scale == 0] = -np.inf
        if allowed is not None:
            filtered = np.full_like(scores, -np.inf)
            rows = [self.position[key] for key in allowed if key in self.position]
            filtered[rows] = scores[rows]
            scores = filtered
        rows = [self.position[key] for key in profile.excluded if key in self.position]
        scores[rows] = -np.inf
        order = np.argsort(-scores, kind="stable")[:POOL]
        order = order[np.isfinite(scores[order])]
        pool = [self.ids[i] for i in order]
        if diversity == 1 or len(pool) < 2:
            return pool[:k]
        relevance = (np.clip(scores[order], -1, 1) + 1) / 2
        order = _mmr(self._units(pool), relevance, diversity, k)
        return [pool[i] for i in order]
