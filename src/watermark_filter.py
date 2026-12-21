"""Reversible exclusions for the public search catalogue, separate from moderation."""

import hashlib
import json
from pathlib import Path

PATH = Path("data/full/watermarks.json")
REASONS = {"reviewed", "template", "brand", "channel", "domain", "handle", "recurring"}


def snapshot(public):
    """Bind the scan to the actual representative images, independent of row order."""
    return hashlib.sha256(json.dumps(sorted(public.items())).encode()).hexdigest()


def exclusions(scan, public):
    if scan["version"] != 1 or scan["snapshot"] != snapshot(public):
        raise ValueError("Rebuild the watermark scan for this catalogue")
    marked = scan["marked"]
    if not isinstance(marked, dict) or not set(marked.values()) <= REASONS:
        raise ValueError("Invalid watermark evidence")
    keys = {k for k, sha in public.items() if sha in marked}
    if len(keys) != len(marked) or len(keys) == len(public):
        raise ValueError("Invalid watermark selection")
    return keys


def apply(catalogue, cleared, path=PATH):
    if not path.exists():
        return 0
    if cleared is None:
        raise ValueError("Watermark scan requires a screened catalogue")
    public = {key: cleared[key] for key in catalogue.items}
    keys = exclusions(json.loads(path.read_text()), public)
    catalogue.exclude(keys)
    return len(keys)
