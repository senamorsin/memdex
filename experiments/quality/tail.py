"""Private shortlist review. Nothing in this module changes the search catalogue."""

import hashlib
import os
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
import uvicorn
from fastapi import Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from experiments.quality.adapt import V2
from experiments.quality.completion import snapshot
from experiments.quality.context import BASE, digest, put, read
from experiments.quality.humor_data import SNAPSHOT, study
from experiments.quality.team import Study, base_app
from experiments.quality.team_sample import _eligible, _excluded, _valid_jpeg
from experiments.quality_rating import WEB, Vote
from src import clearance, duplicates
from src.facets import PATH, Catalogue

ROOT = Path("data/private/tail_review")
SIZE = 15
# Reuse the existing revision, skip and flag handling in an independent database.
# These answers represent editorial decisions, never labels for training.
ENCODE = {"keep": "fun_unsure", "omit": "flat_unsure", "skip": "skip", "flag": "flag"}
DECODE = {v: k for k, v in ENCODE.items()}


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    revision: int = Field(ge=0)
    answer: Literal["keep", "omit", "skip", "flag"]


def draw(scores, files, prior, size=SIZE):
    """Match controls to the number of earlier votes. Protect every prior yes."""
    candidates = [k for k in files if k in scores and 1 not in prior.get(k, ())]
    ranked = sorted(candidates, key=lambda k: (scores[k], k))
    bottom = ranked[:size]
    if len(bottom) != size:
        raise ValueError("Too few candidates")

    def order(label, k):
        return hashlib.sha256(f"tail-v1/{label}/{k}".encode()).digest()

    controls = []
    counts = Counter(len(prior.get(k, ())) for k in bottom)
    for count, n in counts.items():
        others = [k for k in ranked[size:] if len(prior.get(k, ())) == count]
        controls.extend(sorted(others, key=lambda k: order("control", k))[:n])
    if len(controls) != size:
        raise ValueError("Too few matched controls")
    arms = {k: "bottom" if k in bottom else "control" for k in bottom + controls}
    return {k: arms[k] for k in sorted(arms, key=lambda k: order("queue", k))}


def prepare():
    ids, answers, funny = study()
    live = snapshot()
    frozen = read(SNAPSHOT)
    frozen.pop("completed_at")
    if live != frozen:
        raise ValueError("Team votes changed. Recheck the shortlist.")
    source = BASE / "indexed.parquet"
    records = pq.read_table(source, columns=["id", "sha256"]).to_pylist()
    table = pq.read_table(duplicates.UNIQUE)
    aliases, groups, _ = duplicates.validate(table, records)
    visible = clearance.screened(clearance.overlay("full"), source)
    for k, hold in zip(
        table["id"].to_pylist(), table["reported"].to_pylist(), strict=True
    ):
        if hold is not False:
            visible.pop(k, None)
    catalogue = Catalogue(
        PATH, [r["id"] for r in records], cleared=visible, aliases=aliases
    )
    screening, candidates = _eligible()
    blocked = {groups.get(k, k) for k in _excluded()}
    prior = {}
    for vote in live["votes"]:
        prior.setdefault(groups[vote["id"]], []).append(vote["funny"])
    scored = pq.read_table(V2 / "scores.parquet", columns=["id", "sha256", "funny"])
    scores = {
        row["sha256"]: row["funny"]
        for row in scored.to_pylist()
        if row["id"] in catalogue.items and visible.get(row["id"]) == row["sha256"]
    }
    eligible = {
        key: str(path)
        for key, (path, _) in candidates.items()
        if key in scores and key not in blocked and _valid_jpeg(path, key)
    }
    arms = draw(scores, eligible, prior)
    files = {k: eligible[k] for k in arms}
    common = np.isfinite(answers).all(1)
    diagnostics = {}
    for name, mask in (("rated", np.ones(len(ids), bool)), ("shared", common)):
        ranked = np.flatnonzero(mask)[np.argsort(funny[mask])]
        diagnostics[name] = {}
        for pct in (1, 5, 10):
            sample = answers[ranked[: int(np.ceil(len(ranked) * pct / 100))]]
            rates = np.nanmean(sample, axis=1)
            diagnostics[name][str(pct)] = {
                "count": len(rates),
                "yes_rate": float(rates.mean()),
                "any_yes": int((rates > 0).sum()),
                "majority_yes": int((rates > 0.5).sum()),
            }
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if ROOT.is_symlink() or ROOT.stat().st_mode & 0o077:
        raise ValueError("Expected a private review directory")
    protocol = {
        "screening": screening,
        "source": digest(SNAPSHOT),
        "model": digest(V2 / "scores.parquet"),
        "catalogue": digest(duplicates.UNIQUE),
        "arms": arms,
        "queue": list(arms),
        "visible": len(catalogue.items),
        "rated_by_v2": len(scores),
        "eligible": len(eligible),
        "unprotected": sum(1 not in prior.get(k, ()) for k in eligible),
        "diagnostics": diagnostics,
    }
    put(ROOT / "protocol.json", protocol, lock=True)
    print(
        "Visible, scored, eligible, shortlisted:",
        len(catalogue.items),
        len(scores),
        len(eligible),
        len(arms),
        flush=True,
    )
    return arms, files


def create_app(arms, files, database):
    if set(arms) != set(files) or set(arms.values()) != {"bottom", "control"}:
        raise ValueError("Invalid trial records")
    review = Study({"files": files, "people": [list(arms)]}, database)
    token = review.tokens[1]
    app = base_app("rating")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    app.mount("/tail", StaticFiles(directory=WEB / "tail"))

    @app.get("/")
    def page():
        return FileResponse(WEB / "tail/index.html")

    @app.get("/api/state")
    def state():
        items = review.state(token)["items"]
        for item in items:
            if item["answer"] is not None:
                item["answer"] = DECODE[item["answer"]]
        summary = None
        if all(r["answer"] for r in items):
            summary = {k: dict.fromkeys(ENCODE, 0) for k in ("bottom", "control")}
            for item in items:
                _, key = review.card(token, item["id"])
                summary[arms[key]][item["answer"]] += 1
        return {"items": items, "summary": summary}

    @app.get("/image/{card}")
    def image(card: str):
        return review.picture(token, card)

    @app.post("/api/rate")
    def rate(vote: Decision, x_memdex: str | None = Header(default=None)):
        if x_memdex != "rating":
            raise HTTPException(403)
        internal = Vote(id=vote.id, revision=vote.revision, answer=ENCODE[vote.answer])
        record = review.rate(token, internal)
        return {**record, "answer": vote.answer}

    return app


if __name__ == "__main__":
    os.umask(0o077)
    uvicorn.run(
        create_app(*prepare(), ROOT / "decisions.sqlite3"),
        host="127.0.0.1",
        port=8739,
        access_log=False,
        proxy_headers=False,
        ws="none",
    )
