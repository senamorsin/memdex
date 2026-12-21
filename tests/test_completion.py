"""Use a disposable WAL database. No live questionnaire is involved."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.quality.completion import snapshot


class CompletionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manifest = root / "manifest.json"
        self.database = root / "ratings.sqlite3"
        self.people = [["a", "shared"], ["shared", "b"], ["shared", "c"]]
        self.manifest.write_text(json.dumps({"people": self.people}, indent=2))
        self.stamp = hashlib.sha256(json.dumps(self.people).encode()).hexdigest()
        self.db = sqlite3.connect(self.database)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE study(fingerprint TEXT);
            CREATE TABLE votes(person INTEGER, id TEXT, answer TEXT, funny INTEGER, revision INTEGER);
            CREATE VIEW latest_votes AS SELECT * FROM votes JOIN
                (SELECT person, id, max(revision) AS revision FROM votes GROUP BY person, id)
                USING(person, id, revision);
        """)
        with self.db:
            self.db.execute("INSERT INTO study VALUES (?)", (self.stamp,))
            self.db.executemany(
                "INSERT INTO votes VALUES (?,?,?,?,?)",
                [
                    (1, "shared", "fun_current", 1, 1),
                    (1, "a", "flat_old", 0, 1),
                    (1, "a", "fun_unsure", 1, 2),
                    (2, "b", "flat_current", 0, 1),
                    (3, "c", "skip", None, 1),
                ],
            )

    def read(self):
        return snapshot(self.manifest, self.database)

    def report(self):
        with self.db:
            self.db.execute("INSERT INTO votes VALUES (2,'shared','flag',NULL,1)")

    def test_partial_then_completed_by_report(self):
        partial = self.read()
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["progress"], [2, 1, 1])
        self.assertEqual(partial["votes"], [])
        self.report()
        self.assertEqual(
            self.read(),
            {
                "complete": True,
                "progress": [2, 2, 2],
                "flagged": ["shared"],
                "fingerprint": self.stamp,
                "votes": [
                    {"person": 1, "id": "a", "funny": 1},
                    {"person": 2, "id": "b", "funny": 0},
                ],
            },
        )

    def test_concurrent_commit_applies_only_to_next_snapshot(self):
        read_bytes = Path.read_bytes

        def while_reading(path):
            self.report()
            return read_bytes(path)

        with patch.object(Path, "read_bytes", while_reading):
            self.assertFalse(self.read()["complete"])
        self.assertTrue(self.read()["complete"])

    def test_reassignment_and_foreign_votes_rejected(self):
        with self.db:
            self.db.execute("INSERT INTO votes VALUES (1,'b','skip',NULL,1)")
        with self.assertRaisesRegex(ValueError, "outside"):
            self.read()
        self.people[0].reverse()
        self.manifest.write_text(json.dumps({"people": self.people}))
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.read()

    def test_missing_database_is_not_created(self):
        missing = self.database.with_name("missing.db")
        with self.assertRaises(sqlite3.OperationalError):
            snapshot(self.manifest, missing)
        self.assertFalse(missing.exists())
