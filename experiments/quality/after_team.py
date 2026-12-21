"""One-shot, read-only observer for the five existing queues. Run from project root."""

import argparse
import json
import os
import sqlite3
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from experiments.quality.completion import snapshot

OUT = Path("results/quality_team")
PENDING = OUT / "unique.pending.parquet"
SUMMARY = OUT / "summary.json"


def wait_until_done(fingerprint, interval=5):
    last = None
    while True:
        try:
            state = snapshot()
        except sqlite3.OperationalError as error:
            if "locked" not in str(error):
                raise
            time.sleep(interval)
            continue
        if state["fingerprint"] != fingerprint:
            raise ValueError("The study has changed")
        if state["progress"] != last:
            last = state["progress"]
            print("Processed per person:", last, flush=True)
        if state["complete"]:
            if last != [200] * 5:
                raise ValueError("Unexpected team size")
            return state
        time.sleep(interval)


def refresh_search(expected):
    """Only reload a running full-index service from this workspace."""
    command = ["systemctl", "--user"]
    unit = "memdex-web"
    if subprocess.run([*command, "is-active", "--quiet", unit], check=False).returncode:
        return
    cwd = subprocess.check_output(
        [*command, "show", unit, "-p", "WorkingDirectory", "--value"], text=True
    ).strip()
    if Path(cwd).resolve() != Path.cwd():
        return
    client = build_opener(ProxyHandler({}))

    def info():
        with client.open("http://127.0.0.1:8731/api/info", timeout=4) as response:
            return json.load(response)

    if info()["scope"] != "full":
        return
    subprocess.run([*command, "restart", unit], check=True)
    for _ in range(120):
        time.sleep(1)
        try:
            status = info()
        except OSError:
            continue
        base_count = (status.get("final_counts") or {}).get("base", status["count"])
        if (
            status["screened"]
            and base_count
            + status.get("base_excluded_count", 0)
            + status.get("watermark_count", 0)
            == expected["visible"]
            and status["unique_count"] == expected["unique"]
        ):
            return
        raise RuntimeError("Search count mismatch")
    raise RuntimeError("Search service did not start")


def publish(state):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src import clearance, duplicates
    from src.facets import PATH, Catalogue

    source = duplicates.ROOT / "indexed.parquet"
    if not PENDING.exists():
        duplicates.build(PENDING)
    table = pq.read_table(PENDING)
    rows = pq.read_table(source, columns=["id", "sha256", "ocr_raw"]).to_pylist()
    aliases, groups, texts = duplicates.validate(table, rows)
    flagged = {groups[k] for k in state["flagged"]}
    # Keep a reversible, one-row-per-meme catalogue. Leave the archives, locked
    # studies, existing OCR and all vector indices untouched.
    held = [key in flagged for key in table["sha256"].to_pylist()]
    table = table.append_column("reported", pa.array(held))
    allowed = clearance.screened(clearance.overlay("full"), source)
    for key, hold in zip(table["id"].to_pylist(), held, strict=True):
        if hold:
            allowed.pop(key, None)
    catalogue = Catalogue(
        PATH, [r["id"] for r in rows], cleared=allowed, aliases=aliases
    )
    if not catalogue.items:
        raise ValueError("Empty search catalogue")
    stats = {
        "source": len(rows),
        "unique": table.num_rows,
        "copies": len(aliases),
        "groups": len(set(aliases.values())),
        "visible": len(catalogue.items),
        "cleaned_captions": sum(
            texts[r["id"]] != (r["ocr_raw"] or "") for r in rows if r["id"] in texts
        ),
    }
    tmp = duplicates.UNIQUE.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    duplicates.validate(pq.read_table(tmp), rows)
    tmp.replace(duplicates.UNIQUE)
    print("Published:", stats, flush=True)
    return groups, flagged, stats


def run(state):
    if not state["complete"] or state["progress"] != [200] * 5:
        raise ValueError("Unfinished study")
    from experiments.quality.context import put

    groups, flagged, stats = publish(state)
    votes = [r for r in state["votes"] if groups[r["id"]] not in flagged]
    from experiments.quality.team_models import evaluate

    result = {
        "fingerprint": state["fingerprint"],
        "completed_at": state["completed_at"],
        "cleaning": stats,
        "evaluation": evaluate(votes, groups),
    }
    put(SUMMARY, result, lock=True)
    print("Comparison saved:", SUMMARY, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True, mode=0o700)
    # A restart must not replace the first completed snapshot with later edits.
    frozen = OUT / "completed.json"
    if not frozen.exists():
        state = wait_until_done(args.study)
        state["completed_at"] = datetime.now(UTC).isoformat()
        temp = frozen.with_suffix(".tmp")
        temp.write_text(json.dumps(state))
        temp.replace(frozen)
    state = json.loads(frozen.read_text())
    if state["fingerprint"] != args.study:
        raise ValueError("Different study already saved")
    result = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else run(state)
    if result["fingerprint"] != args.study:
        raise ValueError("Mismatched report")
    refresh_search(result["cleaning"])
    (OUT / "finished").write_text(args.study + "\n")
    print("Completed", flush=True)


if __name__ == "__main__":
    main()
