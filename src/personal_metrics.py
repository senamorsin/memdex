"""Shared metrics for offline replay and live, blinded comparisons."""

from statistics import fmean

import numpy as np


def changes(control, ids):
    left = {key: i for i, key in enumerate(control[:20])}
    shifts = [abs(i - left[key]) for i, key in enumerate(ids[:20]) if key in left]
    return {
        "changed10": int(control[:10] != ids[:10]),
        "rank_shift20": fmean(shifts) if shifts else None,
        "overlap10": (
            len(set(control[:10]).intersection(ids[:10])) / 10
            if min(len(ids), len(control)) >= 10
            else None
        ),
    }


def coverage(model, ids, saved, seen_30d=None):
    """Novelty needs a complete thirty-day impression window, distinct from saves."""
    ten = ids[:10]
    labels = [(model.items[key] or {}).get("templates") for key in ten]
    known = [tuple(sorted(label)) for label in labels if label]
    diversity = None
    if len(ten) == 10 and all(key in model.position for key in ten):
        vectors = model._units(ten)
        similarity = (vectors @ vectors.T)[np.triu_indices(10, 1)]
        diversity = float(((1 - np.clip(similarity, -1, 1)) / 2).mean())
    return {
        "diversity10": diversity,
        "repeat10": 1 - len(set(known)) / len(known) if known else None,
        "template_coverage10": len(known) / len(ten) if ten else None,
        "novelty10": (
            len(set(ten) - seen_30d) / len(ten)
            if ten and seen_30d is not None
            else None
        ),
        "saved_leak10": len(saved.intersection(ten)) / len(ten) if ten else None,
        "saved_in_list": len(saved.intersection(ids)),
        "short": int(0 < len(ten) < 10),
        "empty": int(not ten),
    }
