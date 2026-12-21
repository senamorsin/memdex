"""Private study results and one-way reveal for the blind, out-of-domain comparison."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from math import hypot
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import Header, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from scipy.stats import fisher_exact

from experiments.quality.adapt import TRANSFER, V2, verified_summary
from experiments.quality.catalogue import POOL, SCORES, corpus
from experiments.quality.context import (
    AXES,
    BASE,
    CONTROL,
    DATABASE,
    FROZEN,
    OUT,
    ROOT,
    digest,
    read,
)
from experiments.quality.curator import router as curator_router
from experiments.quality.encode import load
from experiments.quality.evaluate import EVALUATION, TEST
from experiments.quality.metrics import wilson
from experiments.quality.participants import checks
from experiments.quality.team_results import router as team_results_router
from experiments.quality.train import DEVELOPMENT, TRAIN, verify_freeze
from experiments.quality.transfer import DECISIONS, DIRECTORY, DISPLAY, PRIVATE, cleared
from experiments.quality_rating import WEB, create_app
from src.clearance import overlay, screened
from src.content_filter import VERSION

MODERATION = OUT / "moderation.json"
FOLLOWUP = OUT / "screened.json"
PAPER = OUT / "Memdex-quality.pdf"


def compare_arms(arms, ratings):
    if set(arms) != {r["id"] for r in ratings} or len(ratings) != len(arms):
        raise ValueError("mismatched confirmation")
    result = {}
    for axis in AXES:
        required = ("funny", "current") if axis == "both" else (axis,)
        groups = {}
        for group in ("top", "random"):
            rows = [r for r in ratings if arms[r["id"]]["arm"] == group]
            if not rows:
                raise ValueError("missing group")
            votes = [
                min(r[key] for key in required)
                for r in rows
                if all(r[key] is not None for key in required)
            ]
            n = len(votes)
            yes = sum(votes)
            groups[group] = {
                "total": len(rows),
                "valid": n,
                "yes": yes,
                "ci95": wilson(yes, n),
                "rate": yes / n if n else None,
            }
        a, b = groups["top"], groups["random"]
        if a["valid"] and b["valid"]:
            difference = a["rate"] - b["rate"]
            groups["difference"] = difference
            # Newcombe's method 10 combines Wilson bounds for independent samples.
            groups["difference_ci95"] = [
                difference - hypot(a["rate"] - a["ci95"][0], b["ci95"][1] - b["rate"]),
                difference + hypot(a["ci95"][1] - a["rate"], b["rate"] - b["ci95"][0]),
            ]
            groups["p_two_sided"] = float(
                fisher_exact([[g["yes"], g["valid"] - g["yes"]] for g in (a, b)]).pvalue
            )
        result[axis] = groups
    return result


def progress(database, fingerprint, arms):
    with closing(sqlite3.connect(database)) as db:
        rec = db.execute(
            "SELECT locked_at, answers FROM locked_studies WHERE manifest_hash=?",
            (fingerprint,),
        ).fetchone()
        n, complete = db.execute(
            "SELECT count(*), count(funny) FROM latest_votes WHERE manifest_hash=?",
            (fingerprint,),
        ).fetchone()
    out = {"locked": False, "seen": n, "rated": complete, "total": len(arms)}
    if rec:
        out.update(
            locked=True, locked_at=rec[0], stats=compare_arms(arms, json.loads(rec[1]))
        )
    return out


def card_data(entries, test, keys, archive):
    """Only anonymous ranks and cleared example IDs ever leave the server."""
    dist = {axis: np.sort([archive[k][axis] for k in keys]) for axis in AXES}
    public = []
    lookup = {}
    for row in entries:
        key = row["id"]
        source = Path(row["image_path"])
        if key in lookup or source.is_symlink() or digest(source) != key:
            raise ValueError("gallery mismatch")
        lookup[key] = source
        pilot = row["bucket"] == "miss"
        bars = []
        for i, axis in enumerate(AXES):
            base = np.sort([v["scores"][i] for v in test]) if pilot else dist[axis]
            bars.append(
                round(100 * int(np.searchsorted(base, row["scores"][i])) / len(base))
            )
        public.append(
            {
                "id": key,
                "bucket": row["bucket"],
                "rank": row["rank"],
                "actual": row["actual"],
                "predicted": [int(z >= 0) for z in row["scores"]],
                "bars": bars,
            }
        )
    return public, lookup


def pair_summary(records):
    """Counts for the original vote snapshot, never the active transfer or second round."""
    cells = [[0, 0], [0, 0]]
    for r in records:
        if r["funny"] is not None and r["current"] is not None:
            cells[r["funny"]][r["current"]] += 1
    return {
        "both": cells[1][1],
        "funny_only": cells[1][0],
        "current_only": cells[0][1],
        "neither": cells[0][0],
    }


def public_results():
    config = verify_freeze()
    evals = read(EVALUATION)
    if evals["model_hash"] != digest(FROZEN) or evals["test_hash"] != digest(TEST):
        raise ValueError("inconsistent evaluation file")
    test = read(TEST)
    dev = read(DEVELOPMENT)
    by_rank = [
        r["both"]
        for r in sorted(test, key=lambda r: -r["scores"][2])
        if r["both"] is not None
    ]
    data = {
        "test": evals["labels"],
        "outcomes": by_rank,
        "n_train": config["n_train"],
        "n_test": config["n_test"],
        "paired": pair_summary(read(TRAIN) + test),
        "development": {
            k: dev[k]
            for k in ("selected", "mode", "metrics", "joint", "edge_sensitivity")
        },
        "weak_counts": dev["audit"]["counts"],
        "archive": read(OUT / "catalogue.json"),
    }
    data["archive"].pop("scoring_hash", None)
    data["archive"].pop("frozen", None)
    if (V2 / "summary.json").is_file():
        result = verified_summary()
        trial = read(TRANSFER)
        if trial["protocol_sha256"] != digest(OUT / "transfer_protocol.json"):
            raise ValueError("Mismatched transfer trial")
        data["adaptation"] = {
            key: result[key]
            for key in (
                "n_mem",
                "n_archive",
                "n_unseen",
                "shared_top20",
                "auc",
                "pairs",
            )
        }
    pool = read(POOL)
    cards, paths = card_data(read(DISPLAY), test, pool, load(SCORES))
    if (OUT / "robustness.json").is_file():
        stats = read(OUT / "robustness.json")
        stability = load(ROOT / "catalogue/stability.parquet")
        data["stability"] = {
            "runs": stats["repetitions"],
            "shared": stats["shared_top20"]["mean"],
            "retained": stats["top20_still_top_decile"]["mean"],
        }
        for card in cards:
            if card["rank"] is None:
                continue
            row = stability[pool[card["rank"] - 1]]
            card["interval"] = [round(row[k]) for k in ("rank05", "rank95")]
    return data, cards, paths


def hidden(db):
    return {
        r[0]
        for r in db.execute(
            "SELECT id FROM votes WHERE answer='flag' UNION SELECT id FROM hidden_gallery"
        )
    }


def portal(manifest, images, database, arms, data, cards, paths):
    fingerprint = digest(manifest)
    if (
        set(arms) != {r["id"] for r in read(manifest)["items"]}
        or set(arms) & paths.keys()
    ):
        raise ValueError("gallery and trial must be disjoint")
    app = create_app(manifest, images, database, blind=True)
    with closing(sqlite3.connect(database)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS hidden_gallery (id TEXT PRIMARY KEY, hidden_at TEXT NOT NULL)"
        )
    app.mount("/study", StaticFiles(directory=WEB / "quality"), name="study")
    app.include_router(curator_router)
    app.include_router(team_results_router)

    @app.get("/results")
    def results():
        return FileResponse(WEB / "quality/index.html")

    @app.get("/report.pdf")
    def paper():
        if PAPER.is_symlink() or not PAPER.is_file():
            raise HTTPException(404)
        return FileResponse(PAPER, media_type="application/pdf", filename=PAPER.name)

    @app.get("/api/report")
    def report():
        with closing(sqlite3.connect(database)) as db:
            blocked = hidden(db)
        transfer = progress(database, fingerprint, arms)
        public = data.copy()
        if not transfer["locked"]:
            public.pop("adaptation", None)
        elif "adaptation" in public:
            trial = read(TRANSFER)
            if (
                trial["locked_at"] != transfer["locked_at"]
                or trial["stats"] != transfer["stats"]
            ):
                raise HTTPException(409, "Несовпадение результатов сравнения")
        return {
            **public,
            "cards": [r for r in cards if r["id"] not in blocked],
            "transfer": transfer,
            "paper": PAPER.is_file() and not PAPER.is_symlink(),
            "checks": {
                name: read(OUT / (name + ".json"))
                for name in ("nested", "expanded")
                if (OUT / (name + ".json")).is_file()
            },
        }

    @app.get("/api/screening")
    def screening():
        if MODERATION.exists():
            result = {
                "done": True,
                **read(FOLLOWUP if FOLLOWUP.is_file() else MODERATION),
            }
            if (OUT / "ocr_audit.json").is_file():
                audit = read(OUT / "ocr_audit.json")
                result["ocr_check"] = {
                    group: stats["core"]["held"] for group, stats in audit.items()
                }
                result["ocr_signals"] = {
                    group: {
                        name: stats["core"][name]
                        for name in ("ocr", "confirmed", "all_signals")
                    }
                    for group, stats in audit.items()
                }
            if (OUT / "search_impact.json").is_file():
                result["search"] = read(OUT / "search_impact.json")
            if (OUT / "vision_agreement.json").is_file():
                result["agreement"] = {
                    key: {
                        source: info["core"]["any_signal"]
                        for source, info in group.items()
                    }
                    for key, group in read(OUT / "vision_agreement.json").items()
                }
            return result
        cache = ROOT / "catalogue/review.jsonl"
        count = 0
        if cache.exists():
            with cache.open("rb") as f:
                count = sum(line.endswith(b"\n") for line in f)
        return {
            "done": False,
            "processed": min(count, data["archive"]["total"]),
            "total": data["archive"]["total"],
        }

    @app.get("/example/{key}")
    def example(key: str):
        path = paths.get(key)
        if path is None or path.is_symlink() or not path.is_file():
            raise HTTPException(404)
        with closing(sqlite3.connect(database)) as db:
            if key in hidden(db):
                raise HTTPException(404)
        try:
            content = path.read_bytes()
        except OSError:
            raise HTTPException(404) from None
        if hashlib.sha256(content).hexdigest() != key:
            raise HTTPException(404)
        return Response(content, media_type="image/jpeg")

    @app.post("/api/hide/{key}")
    def hide(key: str, x_memdex: str | None = Header(default=None)):
        if x_memdex != "rating":
            raise HTTPException(403)
        if key not in paths:
            raise HTTPException(404)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO hidden_gallery VALUES (?,?)",
                (key, datetime.now(UTC).isoformat()),
            )
        return {"ok": True}

    return app


def verify_release():
    private = read(PRIVATE)
    protocol = read(OUT / "transfer_protocol.json")
    if private["batch"] != digest(CONTROL) or private["model"] != digest(FROZEN):
        raise ValueError("mismatched study")
    if (
        digest(PRIVATE) != protocol["commitment"]
        or digest(DISPLAY) != protocol["gallery"]
        or private["policy"] != VERSION
    ):
        raise ValueError("changed trial")
    # Never substitute a different study item if a prior clearance goes stale.
    pool = read(POOL)
    needed = {r["record"]: key for key, r in private["arms"].items()}
    pilot = checks("mem")
    for item in read(DISPLAY):
        if item["bucket"] == "miss":
            if not pilot[item["id"]]["visible"]:
                raise ValueError("A pilot example now requires review")
            continue
        needed[pool[item["rank"] - 1]] = item["id"]
    if not needed.keys() <= set(DECISIONS.read_text().split()):
        raise ValueError("Missing approval for the study")
    if overlay("full").is_file():
        allowed = screened(overlay("full"), BASE / "indexed.parquet")
    else:
        rows = corpus()
        allowed = {k: rows[k]["sha256"] for k in cleared(rows)}
    if any(allowed.get(k) != sha for k, sha in needed.items()):
        raise ValueError("A trial or gallery image now requires review")
    return private


def main():
    private = verify_release()
    data, cards, paths = public_results()
    app = portal(CONTROL, DIRECTORY, DATABASE, private["arms"], data, cards, paths)
    uvicorn.run(app, host="127.0.0.1", port=8735, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
