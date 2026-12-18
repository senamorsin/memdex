"""Export the local SQLite search log without writing to the database.

Run from the project root. Preserve the UTC timestamp text as recorded.
Decode result_ids into a list of strings, keeping null distinct from [].
"""

import argparse
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PRIVATE = Path("data/private")
SCHEMA = pa.schema(
    [
        ("id", pa.int64()),
        ("created_at", pa.string()),
        ("query_text", pa.string()),
        ("mode", pa.string()),
        ("origin", pa.string()),
        ("scope", pa.string()),
        ("k", pa.int64()),
        ("status", pa.string()),
        ("result_ids", pa.list_(pa.string())),
        ("elapsed_ms", pa.float64()),
    ]
)


def batches(connection, typed_only):
    sql = "SELECT " + ", ".join(SCHEMA.names) + " FROM searches"
    if typed_only:
        sql += " WHERE origin = 'typed' AND status = 'ok'"
    cursor = connection.execute(sql + " ORDER BY id")
    while rows := cursor.fetchmany(2048):
        batch = [dict(row) for row in rows]
        for row in batch:
            if row["result_ids"] is None:
                continue
            try:
                ids = json.loads(row["result_ids"])
            except (TypeError, json.JSONDecodeError):
                raise ValueError(f"Invalid result_ids in search {row['id']}") from None
            if not isinstance(ids, list) or not all(
                isinstance(item, str) for item in ids
            ):
                raise ValueError(f"Expected a string array in search {row['id']}")
            row["result_ids"] = ids
        yield batch


def export(db: Path, output: Path, typed_only: bool = False) -> int:
    fmt = output.suffix.lower()
    if fmt not in {".parquet", ".jsonl"}:
        raise ValueError("Choose .parquet or .jsonl for --output")
    db = db.resolve(strict=True)
    if output.exists() and output.samefile(db):
        raise ValueError("Output must be separate from the source database")

    count = 0
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.row_factory = sqlite3.Row
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # A failed export must leave any previous snapshot intact.
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                os.fchmod(stream.fileno(), 0o600)
                data = batches(connection, typed_only)
                if fmt == ".parquet":
                    with pq.ParquetWriter(stream, SCHEMA, compression="zstd") as writer:
                        for batch in data:
                            writer.write_table(
                                pa.Table.from_pylist(batch, schema=SCHEMA)
                            )
                            count += len(batch)
                else:
                    for batch in data:
                        for row in batch:
                            line = json.dumps(row, ensure_ascii=False, allow_nan=False)
                            stream.write((line + "\n").encode("utf-8"))
                        count += len(batch)
                stream.flush()
                os.fsync(stream.fileno())
                tmp.replace(output)
            finally:
                tmp.unlink(missing_ok=True)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PRIVATE / "searches.sqlite3")
    parser.add_argument(
        "--output",
        type=Path,
        default=PRIVATE / "searches.parquet",
        help="Local output ending in .parquet or .jsonl",
    )
    parser.add_argument(
        "--typed-only",
        action="store_true",
        help="Only rows with origin=typed and status=ok",
    )
    args = parser.parse_args()
    try:
        total = export(args.db, args.output, args.typed_only)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.error(str(error))
    print(f"Exported {total} rows to {args.output}")
