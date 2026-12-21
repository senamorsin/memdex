"""Conservative follow-up for missed OCR signals. This pass only adds review holds."""

import re
from copy import deepcopy

from src.content_filter import CATEGORIES, normalize_text, variants

REVISION = "review-1"
COMPOUND = re.compile(
    r"(?<!\w)(?:[а-я]{2,}[оа]|(?:под|раз|об|с|в|от)[ъь]|ни|не|про|за|на|вы)"
    r"еб(?:[ыо]|о[вм]|ск[а-я]*|[анулкиет][а-я]*)?(?!\w)"
)
DOUBLE_MEANING = re.compile(r"\b(?:my|your|his|our|their)\s+(?:nuts|balls)\b")


def additional_signals(text):
    normalized = normalize_text(text)
    findings = {}
    for v in (normalized, *variants(normalized)):
        if COMPOUND.search(v):
            findings["profanity"] = "compound"
        if DOUBLE_MEANING.search(v):
            findings["sexual"] = "ambiguous_phrase"
    return findings


def restrict(decision, text, audited=()):
    if not decision["visible"]:
        return decision
    flags = additional_signals(text)
    if not flags and not audited:
        return decision
    out = deepcopy(decision)
    for category in flags.keys() | set(audited):
        if category not in CATEGORIES:
            raise ValueError("unknown audit label")
        status = out["categories"][category]
        status["state"] = "unsure"
        if category in flags:
            status["evidence"].append(flags[category])
        if category in audited:
            status["evidence"].append("ocr_audit")
    out["review"] = sorted(flags.keys() | set(audited))
    out["visible"] = False
    return out
