"""Stateless ranking using only the current public neighbour index."""

import math
from itertools import islice

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing import Annotated, Literal


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(max_length=200)
    variant: Literal["personal", "discover", "feed"] = "personal"
    weight: float = Field(default=0.1, ge=0, le=0.1)


def ranks(values):
    # Midranks for ties, with constant signals contributing no preference.
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return ((counts.cumsum() - (counts + 1) / 2) / (len(values) - 1))[inverse]


def unit_rows(matrix):
    rows = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(norms, 1e-8)


def diversify(keys, relevance, rows, limit):
    remaining = np.ones(len(keys), dtype=bool)
    similarity = np.zeros(len(keys))
    result = []
    for _ in range(min(limit, len(keys))):
        score = 0.8 * relevance - 0.2 * similarity
        i = int(np.argmax(np.where(remaining, score, -np.inf)))
        remaining[i] = False
        result.append(keys[i])
        similarity = np.maximum(similarity, (1 + rows @ rows[i]) / 2)
    return result


def item_rrf(keys, matrix, seeds, allowed, excluded):
    """Fuse up to five newest seeds. The public index contains unit rows."""
    fused = {}
    similarities = seeds @ matrix.T
    for age, scores in enumerate(similarities):
        ordered = np.argsort(-scores, kind="stable")
        neighbours = (keys[i] for i in ordered if np.isfinite(scores[i])
                      and keys[i] in allowed and keys[i] not in excluded)
        weight = 2 ** (-age / 30)
        for rank, key in enumerate(islice(neighbours, 50), start=1):
            fused[key] = fused.get(key, 0.0) + weight / (60 + rank)
    return fused


def reorder(engine, ids, prefs, k, emotion=None):
    feed = prefs.variant == "feed"
    default = [] if feed else ids[:k]
    if getattr(engine, "related", None) is None:
        return default
    keys, matrix = engine.related
    index = engine.related_index
    saved = engine.catalogue.unique(prefs.ids)
    history = [index[key] for key in saved if key in index]
    if not history:
        return default
    seeds = matrix[history[:5]]
    seeds = seeds[np.isfinite(seeds).all(axis=1) & (np.linalg.norm(seeds, axis=1) > 1e-6)]
    if not len(seeds):
        return default
    excluded = set(saved)
    if feed:
        fused = item_rrf(keys, matrix, seeds, engine._eligible(emotion), excluded)
        return sorted(fused, key=fused.get, reverse=True)[:k]

    discover = prefs.variant == "discover"
    candidates = [key for key in ids if not discover or key not in excluded]
    head = candidates[:20]
    n = len(head)
    if n < 2 or any(key not in index for key in head):
        return candidates[:k]
    rows = unit_rows(matrix[[index[key] for key in head]])
    relevance = np.linspace(1, 0, n)
    if discover:
        ordered = diversify(head, relevance, rows, n)
    else:
        if not prefs.weight:
            return default
        fused = item_rrf(keys, matrix, seeds, engine._eligible(emotion), excluded)
        affinity = np.array([fused.get(key, 0.0) for key in head])
        if np.ptp(affinity) < 1e-7:
            return default
        g = prefs.weight * (1 - math.exp(-len(history) / 15))
        score = (1 - g) * relevance + g * ranks(affinity)
        if getattr(getattr(engine, "hybrid", None), "spec", {}).get("keep_first"):
            score[0] = np.inf
        ordered = [head[i] for i in np.argsort(-score, kind="stable")]
    return (ordered + candidates[n:])[:k]
