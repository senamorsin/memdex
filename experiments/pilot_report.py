"""Print aggregate counts locally without revealing visitors or search text."""
from contextlib import closing
from pathlib import Path
import sqlite3
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--sirius2", action="store_true")
folder = "sirius2" if parser.parse_args().sirius2 else "pilot"
path = Path(__file__).resolve().parents[1] / "run" / folder / "interactions.sqlite3"
with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
    print("Участники с событиями", db.execute(
        "SELECT COUNT(DISTINCT visitor) FROM events").fetchone()[0])
    print("Раздел / действие / событий / участников")
    for row in db.execute("""SELECT origin,action,count(*),count(DISTINCT visitor)
                              FROM events GROUP BY origin,action ORDER BY origin,action"""):
        print(*row)
    print("Уникальные показы в ленте", db.execute("""
        SELECT count(*) FROM (SELECT DISTINCT visitor,item FROM events
        WHERE origin='feed' AND action='view')""").fetchone()[0])
