"""Private study inputs. No answer lookup for held-out items during model selection."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from experiments.quality.encode import ROOT
from experiments.quality_rating import DATABASE, MANIFEST

OUT = Path("results/quality_v1")
SECOND = ROOT / "session2.json"
CONTROL = ROOT / "transfer.json"
BASE = Path("data/full")
FROZEN = OUT / "frozen.json"
AXES = ("funny", "current", "both")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def put(path, data, *, lock=False):
    data = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if lock and path.exists():
        if path.read_text() != data:
            raise ValueError(f"Protected output {path} changed. Use a separate run.")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(data)
    temp.replace(path)


def load_ratings(paths, split, db=DATABASE):
    """Only request the indicated fold. Skip and report actions are not votes."""
    if split == "test" and not FROZEN.exists():
        raise ValueError("Freeze a model before opening held-out labels")
    records = []
    seen = set()
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        for path in paths:
            stamp = digest(path)
            for row in read(path)["items"]:
                key = row["id"]
                if key in seen:
                    raise ValueError("Duplicate study item")
                seen.add(key)
                if row["split"] != split:
                    continue
                answer = conn.execute(
                    "SELECT * FROM latest_votes WHERE id=?", (key,)
                ).fetchone()
                if not answer:
                    raise ValueError(f"Unfinished questionnaire {path}")
                if answer["manifest_hash"] != stamp:
                    raise ValueError("Answer from another study")
                if answer["funny"] is None:
                    continue
                funny = answer["funny"]
                current = answer["current"]
                both = None if current is None else min(funny, current)
                records.append(
                    {
                        "id": key,
                        "session": path.stem,
                        "funny": funny,
                        "current": current,
                        "both": both,
                        "revision": answer["revision"],
                        "saved_at": answer["saved_at"],
                    }
                )
    return records


def mem_manifests(second=False):
    return [MANIFEST, SECOND] if second else [MANIFEST]


def embed(base, stem, ids):
    with np.load(base / (stem + ".npz"), allow_pickle=False) as data:
        keys = data["ids"].tolist()
        vec = data["X"]
    ix = {key: i for i, key in enumerate(keys)}
    if len(keys) != len(ix) or len(keys) != len(vec) or not np.isfinite(vec).all():
        raise ValueError(stem)
    return vec[[ix[k] for k in ids]]


def indexed(stem, keys):
    model, field = stem.split("_")
    path = Path("artifacts/embeddings") / (
        "mistral/full" if model == "mistral" else f"full/{model}/{field}"
    )
    ids = read(path / "ids.json")
    matrix = np.load(path / "vectors.npy", mmap_mode="r")
    ix = {key: i for i, key in enumerate(ids)}
    if len(ids) != len(ix) or len(ids) != len(matrix):
        raise ValueError("Misaligned index")
    result = np.zeros((len(keys), matrix.shape[1]), np.float32)
    order = np.array([ix.get(k, -1) for k in keys])
    if field != "ocr" and (order < 0).any():
        raise ValueError("Missing document vectors")
    result[order >= 0] = matrix[order[order >= 0]]
    return result


def labels(records):
    return np.array(
        [[r[k] if r[k] is not None else -1 for k in AXES] for r in records], dtype=int
    )
