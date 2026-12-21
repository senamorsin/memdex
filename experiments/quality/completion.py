"""Read a consistent team progress snapshot without starting the questionnaire."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def snapshot(
    manifest=Path("data/quality_team/manifest.json"),
    database=Path("data/private/team_ratings.sqlite3"),
):
    """Release the latest usable humor votes only once every queue is finished."""
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        study = db.execute("SELECT fingerprint FROM study").fetchall()
        people = json.loads(Path(manifest).read_bytes())["people"]
        fingerprint = hashlib.sha256(json.dumps(people).encode()).hexdigest()
        if study != [(fingerprint,)]:
            raise ValueError("Team assignments and database do not match")
        if not isinstance(people, list) or not people:
            raise ValueError("Empty team")
        queues = {}
        for person, queue in enumerate(people, 1):
            if (
                not isinstance(queue, list)
                or not queue
                or len(set(queue)) != len(queue)
            ):
                raise ValueError("Invalid team queue")
            queues[person] = set(queue)

        # A report by any participant holds the image for all assigned queues.
        flagged = {r[0] for r in db.execute("SELECT id FROM votes WHERE answer='flag'")}
        done = {person: queue & flagged for person, queue in queues.items()}
        votes = []
        for person, key, answer, funny in db.execute(
            "SELECT person, id, answer, funny FROM latest_votes ORDER BY person, id"
        ):
            if person not in queues or key not in queues[person]:
                raise ValueError("Vote outside assigned queue")
            done[person].add(key)
            if key in flagged or answer == "skip":
                continue
            if funny not in (0, 1):
                raise ValueError("Missing humor label")
            votes.append({"person": person, "id": key, "funny": funny})

    complete = done == queues
    return {
        "complete": complete,
        "progress": [len(keys) for keys in done.values()],
        "votes": votes if complete else [],
        "flagged": sorted(flagged),
        "fingerprint": fingerprint,
    }
