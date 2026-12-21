"""Shared candidate and shortlist scoring. All matrices share the caller's ID order."""

import numpy as np


def standard(scores):
    valid = np.isfinite(scores)
    safe = np.where(valid, scores, 0.0)
    count = valid.sum(-1, keepdims=True).clip(min=1)
    center = safe.sum(-1, keepdims=True) / count
    shifted = np.where(valid, safe - center, 0.0)
    std = np.sqrt((shifted**2).sum(-1, keepdims=True) / count)
    return (shifted / std.clip(min=1e-6)).astype(np.float32)


def features(raw, name):
    """nf40 means 40% OCR. Absent OCR falls back to the full description."""
    if name in raw:
        return raw[name]
    family, weight = name[:2], int(name[2:]) / 100
    ocr = raw[family + "_ocr"]
    desc = raw[family + "_desc"]
    return np.where(np.isfinite(ocr), weight * ocr + (1 - weight) * desc, desc)


def channels(name):
    if name in ("image", "lex", "words") or "_" in name:
        return [name]
    return [name[:2] + "_ocr", name[:2] + "_desc"]


def required(*specs):
    return {k for spec in specs for field in spec["weights"] for k in channels(field)}


def feature(raw, name, method):
    scores = features(raw, name)
    valid = np.isfinite(scores)
    if name in ("lex", "words"):
        valid &= scores > 0
    if method == "z":
        return standard(scores)
    if method == "cos":
        return np.where(valid, scores, 0.0)
    # zero is reserved for absent or truncated channels
    smoothing, depth = map(int, method.split("/"))
    order = np.argsort(-scores, axis=-1, kind="stable")[..., :depth]
    values = np.zeros_like(scores, dtype=np.float32)
    weights = 1 / (smoothing + np.arange(1, order.shape[-1] + 1, dtype=np.float32))
    np.put_along_axis(values, order, weights, axis=-1)
    values[~valid] = 0.0
    return values


def combine(raw, spec):
    return sum(
        weight * feature(raw, name, spec["method"])
        for name, weight in spec["weights"].items()
    )


def shortlist(raw, spec):
    score = combine(raw, spec["pool"])
    order = np.argsort(-score, kind="stable")[:100]
    if spec.get("rank"):
        score = combine(raw, spec["rank"])
        order = order[np.argsort(-score[order], kind="stable")]
    return order, score[order]


def refine(scores, logits, depth, alpha, keep_first=False):
    """Permute just the requested prefix of the 100 candidates."""
    size = min(scores.shape[-1], depth)
    a = scores[..., :size]
    b = logits[..., :size]
    by = (1 - alpha) * standard(a) + alpha * standard(b)
    if keep_first:
        by[..., 0] = np.inf
    return np.argsort(-by, axis=-1, kind="stable")


class HybridIndex:
    """Map all channels by ID. Matrices stay in the original mmap files."""

    def __init__(self, spec, ids, matrices):
        self.spec = spec
        self.ids = list(ids)
        self.index = {}
        index = {k: i for i, k in enumerate(ids)}
        if len(index) != len(ids) or len(index) < spec["candidate_count"]:
            raise ValueError("Invalid hybrid index")
        for field in sorted(required(spec["pool"], spec["rank"])):
            keys, mat = matrices[field]
            if len(keys) != len(mat) or len(set(keys)) != len(keys):
                raise ValueError("Invalid mapping for " + field)
            if field in ("image", "nf_desc") and len(keys) != len(ids):
                raise ValueError("Incomplete primary channel " + field)
            self.index[field] = (np.array([index[k] for k in keys]), mat)

    def retrieve(self, text_vec, image_vec, *, allowed=None):
        # Restrict document scores before normalization and top-100 selection.
        # Slice the score arrays rather than copying the embedding matrices.
        selected = None
        if allowed is not None:
            selected = [i for i, key in enumerate(self.ids) if key in allowed]
            if not selected:
                return [], np.empty(0, dtype=np.float32)
        raw = {}
        for name, (position, matrix) in self.index.items():
            value = np.full(len(self.ids), -np.inf, dtype=np.float32)
            value[position] = matrix @ (image_vec if name == "image" else text_vec)
            raw[name] = value if selected is None else value[selected]
        order, scores = shortlist(raw, self.spec)
        if selected is not None:
            order = np.asarray(selected)[order]
        return [self.ids[i] for i in order], scores

    def rerank(self, q, ids, scores, edge, records):
        depth = min(self.spec["depth"], len(ids))
        if not depth:
            return ids
        b = self.spec["batch_size"]
        logits = np.concatenate(
            [
                edge.score(q, ids[i : min(i + b, depth)], records)
                for i in range(0, depth, b)
            ]
        )
        idx = refine(scores, logits, depth, self.spec["alpha"], self.spec["keep_first"])
        return [ids[i] for i in idx] + ids[depth:]
