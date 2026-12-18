"""Fetch the pinned moderation model or the reference images for template matching."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from src.moderation import MODEL, REVISION, WEIGHTS


def fetch(url, target, digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    file = target if target.exists() else target.with_suffix(target.suffix + ".part")
    if file != target:
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "180", url, "-o", file],
            check=True,
        )
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {file} from {url}")
    if file != target:
        file.replace(target)
    print("verified", target, flush=True)


def templates():
    catalog = Path("experiments/template_catalog.json")
    folder = Path("data/raw/templates")
    for item in json.loads(catalog.read_text()):
        if not item["id"].isdecimal() or not item["url"].startswith("https://i.imgflip.com/"):
            raise ValueError("Invalid template entry")
        fetch(item["url"], folder / (item["id"] + ".img"), item["sha256"])
    (folder / "catalog.json").write_bytes(catalog.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["moderation", "templates"])
    if parser.parse_args().asset == "templates":
        templates()
    else:
        fetch(
            f"https://huggingface.co/Sunxyw/nsfwjs-onnx/resolve/{REVISION}/onnx/{MODEL.name}",
            MODEL,
            WEIGHTS,
        )
