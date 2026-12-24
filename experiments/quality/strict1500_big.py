"""Private second pass on the frozen 1,500-row sample. No reference labels or publication."""

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import statistics
import subprocess
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, sleep

import httpx

from experiments.quality import strict_jev as jev
from experiments.quality import strict_policy as policy
from experiments.quality.strict1500_sample import REPORT, WORK
from experiments.quality.strict1500_small import COUNT, digest

THRESHOLD = 0.30
RUNTIME = Path("data/private/strict_pilot/qev/serve")
MODEL = "OneJev1.6-4B.Q4_K_M"
GPU_LAYERS = 8
IMAGE_TOKENS = 384


def read_rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def load():
    source = WORK / "sample.jsonl"
    processed = WORK / "preprocessed.jsonl"
    sample = json.loads((REPORT / "sample.json").read_text())
    prep = json.loads((REPORT / "preprocess.json").read_text())
    rows = read_rows(processed)
    if (
        len(rows) != COUNT
        or len({r["sha256"] for r in rows}) != COUNT
        or not digest(source) == sample["sha256"] == prep["input_sha256"]
        or digest(processed) != prep["output_sha256"]
        or sample["primary"]["small"] != THRESHOLD
        or Counter(r["source"] for r in rows) != sample["sample"]
        or any(
            any(row[k] != value for k, value in old.items())
            for old, row in zip(read_rows(source), rows, strict=True)
        )
    ):
        raise ValueError("Invalid sample or preprocessing manifest")
    return rows, prep["output_sha256"]


def signals(rows, input_sha):
    start = perf_counter()
    cache, close = policy.previous_data(rows)
    phash_s = perf_counter() - start
    decisions = []
    for row in rows:
        key = row["sha256"]
        reasons = policy.flags(row, cache.get(key))
        if key in close:
            reasons.add("similar")
        decisions.append({"sha256": key, "signals": sorted(reasons)})
    elapsed = perf_counter() - start
    path = WORK / "signals.jsonl"
    report = REPORT / "signals.json"
    lines = "".join(json.dumps(d) + "\n" for d in decisions)
    if path.exists() and path.read_text() != lines:
        raise ValueError("Signals changed since the previous run")
    if not path.exists():
        write(path, lines)
    stats = {
        "input": input_sha,
        "rows": len(rows),
        "output_sha256": digest(path),
    }
    if report.exists():
        old = json.loads(report.read_text())
        if any(old[k] != v for k, v in stats.items()):
            raise ValueError("Stale signal report")
    else:
        stats.update(
            seconds=elapsed, rules_s=elapsed - phash_s, phash_and_archive_s=phash_s
        )
        write(report, json.dumps(stats, indent=2) + "\n")
    print(f"Rules and pHash complete in {elapsed:.2f} s", flush=True)
    return decisions, stats["output_sha256"]


def select(rows, decisions, predictions, fingerprint):
    subset = []
    for row, decision, pred in zip(rows, decisions, predictions, strict=True):
        if (
            not row["sha256"] == decision["sha256"] == pred["sha256"]
            or pred["config"] != fingerprint
        ):
            raise ValueError("Mismatched or reordered first pass")
        risk = max(jev.valid(pred["scores"]).values())
        if not decision["signals"] and risk < THRESHOLD:
            subset.append(row)
    return subset


def shortlist(rows, input_sha, decisions):
    small = json.loads((REPORT / "jev-0.8b.json").read_text())
    path = WORK / "jev-0.8b.jsonl"
    if (
        small["rows"] != COUNT
        or small["input"] != input_sha
        or small["model"] != "0.8b"
        or small["questions"] != jev.QUESTIONS
        or small["side"] != jev.SIDE
        or small["scores_sha256"] != digest(path)
    ):
        raise ValueError("Invalid first-stage model or inputs")
    return select(rows, decisions, read_rows(path), small["config"]), small[
        "scores_sha256"
    ]


@contextmanager
def local_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(RUNTIME),
        "--gpu-layers",
        str(GPU_LAYERS),
        "--image-tokens",
        str(IMAGE_TOKENS),
        "--port",
        str(port),
    ]
    with (
        (WORK / "qev-4b.log").open("a") as log,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=240, trust_env=False
        ) as client,
    ):
        proc = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("qev exited, see the private log")
                try:
                    health = client.get("/health", timeout=2).raise_for_status().json()
                except httpx.HTTPError:
                    sleep(1)
                    continue
                if health.get("model") != MODEL or health.get("status") != "ok":
                    raise RuntimeError("Unexpected server or model")
                yield client
                return
            raise TimeoutError("qev failed to start")
        finally:
            # The qev wrapper owns a separate llama-server subprocess.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                proc.wait()


def resume(path, rows, fingerprint):
    if not path.exists():
        return []
    prior = []
    with path.open("rb+") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                if path.suffix != ".tmp":
                    raise ValueError("Truncated result file")
                f.truncate(f.tell() - len(line))
                break
            pred = json.loads(line)
            if (
                len(prior) >= len(rows)
                or pred["sha256"] != rows[len(prior)]["sha256"]
                or pred["config"] != fingerprint
                or not math.isfinite(pred["seconds"])
                or pred["seconds"] < 0
            ):
                raise ValueError("Stale 4B checkpoint")
            jev.valid(pred["scores"])
            prior.append(pred["seconds"])
    return prior


def run(rows, input_sha, small_sha, signals_sha):
    config = {
        "model": "4b",
        "device": "qev-gguf",
        "input": input_sha,
        "side": jev.SIDE,
        "questions": jev.QUESTIONS,
        "gpu_layers": GPU_LAYERS,
        "image_tokens": IMAGE_TOKENS,
        "gguf": MODEL,
        "small_threshold": THRESHOLD,
        "small_sha256": small_sha,
        "signals_sha256": signals_sha,
    }
    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    out = WORK / "jev-4b.jsonl"
    tmp = out.with_suffix(".tmp")
    report = REPORT / "jev-4b.json"
    times = resume(out if out.exists() else tmp, rows, fingerprint)
    if report.exists():
        old = json.loads(report.read_text())
        if (
            len(times) != len(rows)
            or old["scores_sha256"] != digest(out)
            or old["config"] != fingerprint
        ):
            raise ValueError("Stale final results")
        return
    init = 0.0
    if len(times) < len(rows):
        if out.exists():
            raise ValueError("Partial final results")
        start = perf_counter()
        with local_server() as client, tmp.open("a", buffering=1) as stream:
            init = perf_counter() - start
            print(f"4B ready in {init:.2f} s", flush=True)
            for row in rows[len(times) :]:
                t = perf_counter()
                scores = jev.predict(row, client, None)
                times.append(perf_counter() - t)
                result = {
                    "sha256": row["sha256"],
                    "scores": scores,
                    "seconds": times[-1],
                    "config": fingerprint,
                }
                print(json.dumps(result, allow_nan=False), file=stream)
                if len(times) == 1 or len(times) % 16 == 0:
                    print(
                        f"4B progress {len(times) / len(rows):.1%}, {sum(times):.1f} s",
                        flush=True,
                    )
    if not out.exists():
        if not rows:
            tmp.touch()
        tmp.replace(out)
    config.update(
        rows=len(rows),
        seconds=sum(times),
        median_s=statistics.median(times) if times else None,
        init_s=init,
        scores_sha256=digest(out),
        config=fingerprint,
    )
    write(report, json.dumps(config, indent=2) + "\n")
    print(f"4B finished in {sum(times):.1f} s", flush=True)


def wait_for(name, data):
    while not ((REPORT / name).is_file() and (WORK / data).is_file()):
        sleep(5)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--signals-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.wait:
        wait_for("preprocess.json", "preprocessed.jsonl")
    rows, sha = load()
    decisions, signals_sha = signals(rows, sha)
    if args.signals_only:
        return
    if args.wait:
        wait_for("jev-0.8b.json", "jev-0.8b.jsonl")
        # Allow the small model's process to release the GPU after its report.
        sleep(3)
    subset, small_sha = shortlist(rows, sha, decisions)
    run(subset, sha, small_sha, signals_sha)


if __name__ == "__main__":
    main()
