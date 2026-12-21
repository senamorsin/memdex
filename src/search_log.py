"""Private, local record of submitted searches. No HTTP headers or visitor identifiers."""

import json
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_DB = Path("data/private/searches.sqlite3")


class SearchLog:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        # SQLite has one WAL writer. Serialise short commits here instead
        # of letting 40 connections compete with SQLite busy backoff.
        self.lock = threading.Lock()
        self.db = sqlite3.connect(
            self.path, timeout=10, isolation_level=None, check_same_thread=False
        )
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS searches (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    k INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'ok', 'error')),
                    result_ids TEXT,
                    elapsed_ms REAL
                )
            """)

    def close(self):
        with self.lock:
            self.db.close()

    def begin(self, query, mode, origin, scope, k):
        # Commit before the GPU queue. A process interruption leaves a visible pending row.
        with self.lock:
            return self.db.execute(
                """INSERT INTO searches (created_at, query_text, mode, origin, scope, k, status)
                   VALUES (?, ?, ?, ?, ?, ?, 'pending')""",
                (
                    datetime.now(UTC).isoformat(timespec="milliseconds"),
                    query,
                    mode,
                    origin,
                    scope,
                    k,
                ),
            ).lastrowid

    def finish(self, row, ids, elapsed_ms):
        with self.lock:
            self.db.execute(
                "UPDATE searches SET status=?, result_ids=?, elapsed_ms=? WHERE id=?",
                (
                    "error" if ids is None else "ok",
                    None if ids is None else json.dumps(ids),
                    elapsed_ms,
                    row,
                ),
            )
