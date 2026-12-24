"""Minute samples of local readiness. Never submit a job or infer uptime across gaps."""

import argparse
import os
import sqlite3
import subprocess
import time
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import httpx

DATABASE = Path("results/uptime.sqlite3")
RETENTION = 30 * 86400
LABELS = ("API", "Qwen", "Gemma", "FLUX", "FLUX резерв", "Генерация", "Генерация с LLM")


def get(url, socket=None, *, timeout=6):
    try:
        # A fresh client per request prevents cookies crossing loopback ports.
        transport = httpx.HTTPTransport(uds=socket, trust_env=False)
        with httpx.Client(
            transport=transport,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            response = client.get(url)
            data = response.json() if response.status_code == 200 else None
            return data if isinstance(data, dict) else {}
    except (httpx.HTTPError, OSError, ValueError):
        return {}


def systemctl(*args):
    return subprocess.check_output(
        ["systemctl", "--user", *args], stderr=subprocess.DEVNULL, text=True, timeout=2
    ).strip()


def flux(suffix):
    name = f"memdex-flux{suffix}-tunnel"
    unit = name + ".service"
    try:
        systemctl("is-enabled", "--quiet", unit)
        work = systemctl("show", unit, "--value", "-p", "WorkingDirectory")
        if work != str(Path.cwd()):
            return None
        socket = Path(os.environ["XDG_RUNTIME_DIR"]) / name / "flux.sock"
    except (subprocess.SubprocessError, OSError, KeyError):
        return None
    status = get("http://127.0.0.1/health", str(socket))
    return status.get("size") == 768 and status.get("available") is True


def sample():
    # Allow the web app to finish its six-second FLUX check and report
    # available=False instead of counting a worker outage as an API outage.
    status = get("http://127.0.0.1:8731/api/generation", timeout=8)
    available = status.get("available")
    qwen = get("http://127.0.0.1:11471/health").get("status") == "ok"
    gemma = get("http://127.0.0.1:11472/health").get("status") == "ok"
    return (
        isinstance(available, bool),
        qwen,
        gemma,
        flux(""),
        flux("-fallback"),
        available is True,
    )


def record(path, now, flags):
    path.parent.mkdir(parents=True, exist_ok=True)
    minute = now // 60 * 60
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS samples (
            stamp INTEGER PRIMARY KEY, api, qwen, gemma, flux, fallback, available
        )""")
        db.execute("DELETE FROM samples WHERE stamp <= ?", (minute - RETENTION,))
        db.execute(
            "INSERT OR REPLACE INTO samples VALUES (?,?,?,?,?,?,?)", (minute, *flags)
        )


def report(path, now):
    minute = now // 60 * 60
    rows = []
    if path.is_file() and path.stat().st_size:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            rows = db.execute(
                """SELECT *, available AND (qwen OR gemma) FROM samples
                   WHERE stamp > ? AND stamp <= ? ORDER BY stamp""",
                (minute - RETENTION, minute),
            ).fetchall()
    if not rows:
        print("За последние 30 дней проверок нет.")
        return
    times, *columns = zip(*rows)
    span = [
        time.strftime("%d.%m.%Y %H:%M", time.localtime(t))
        for t in (times[0], times[-1])
    ]
    print(f"Замеры с {span[0]} по {span[1]} · доля успешных проверок")
    # Include missed minutes after the last sample, except the current open minute.
    gaps = [(b - a) // 60 - 1 for a, b in pairwise((*times, minute)) if b - a > 60]
    print(
        f"Проверок {len(rows)} · минут с замерами {len(times)} · пропусков {len(gaps)} ({sum(gaps)} мин)"
    )
    for label, column in zip(LABELS, columns, strict=True):
        known = [value for value in column if value is not None]
        if known:
            good = sum(known)
            print(f"{label}  {good / len(known):.2%} ({good}/{len(known)})")
        else:
            print(f"{label}  нет данных")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    if not parser.parse_args().watch:
        return report(DATABASE, int(time.time()))
    while True:
        started = time.monotonic()
        record(DATABASE, int(time.time()), sample())
        time.sleep(max(0, 60 - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
