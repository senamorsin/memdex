"""One first result per topic for the frozen December benchmark, outside user accounts."""

import fcntl
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import httpx

from experiments.quality.final100_topics import GROUPS
from experiments.quality.generation_study import yield_to_site
from src import flux_bridge, generation_translation, local_llm, meme_ideas

ROOT = Path("results/generation_final100")
REVISION = "c2036dc9b620aa8f325bb3ae55036c656e75bd9a"
SOURCES = ("src", "experiments/flux_worker.py")
STYLE = "comic"
PER_GROUP = 20


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def elapsed(start):
    return round(time.monotonic() - start, 4)


def store(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(content, bytes):
        temp.write_bytes(content)
    else:
        temp.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def plan():
    rows = []
    for pos in range(25):
        for group, topics in GROUPS.items():
            rows.append(
                {
                    "index": len(rows) + 1,
                    "group": group,
                    "topic": topics[pos],
                    "reserve": pos >= PER_GROUP,
                    "style": STYLE,
                }
            )
    return rows


def save(row):
    store(ROOT / f"{row['index']:03}.json", row)
    print(now(), row["index"], row["status"], row.get("error", ""), flush=True)


def error(row, exc, phase):
    kind = type(exc).__name__
    if isinstance(exc, httpx.HTTPStatusError):
        kind += str(exc.response.status_code)
    if isinstance(exc, ValueError) and str(exc) == flux_bridge.MODERATION_ERROR:
        kind = "screened"
    row.update(status="failed", error=f"{phase}/{kind}", finished=now())
    save(row)


def draft(row):
    start = time.monotonic()
    row.update(status="drafting", started=now(), llm=[])
    save(row)
    real_post = httpx.post

    def track(url, **kwargs):
        phase = kwargs["json"]["response_format"]["json_schema"]["name"]
        call = {"task": phase, "model": "Gemma" if url == local_llm.GEMMA else "Qwen"}
        row["llm"].append(call)
        then = time.monotonic()
        try:
            response = real_post(url, **kwargs)
            call["http"] = response.status_code
            return response
        finally:
            call["seconds"] = elapsed(then)

    # Count HTTP calls (including normal draft revisions) without changing parameters.
    # This producer is serial. GPU workers use their own httpx.Client instances.
    with patch.object(local_llm.httpx, "post", track):
        try:
            row.update(meme_ideas.draft(row["topic"]))
        except (RuntimeError, ValueError) as exc:
            row["idea_s"] = elapsed(start)
            error(row, exc, "idea")
            return False
        row["idea_s"] = elapsed(start)
        then = time.monotonic()
        prepared = generation_translation.PreparedScene(row["prompt"])
        prepared.run()
        row["candidate"] = prepared.result()
        row["translation_s"] = elapsed(then)
    row["status"] = "ready"
    save(row)
    return True


def render(row, renderer, name, enqueued):
    yield_to_site(renderer)
    row.update(
        worker=name, queue_s=elapsed(enqueued), status="rendering", render_started=now()
    )
    save(row)
    job = generation_translation.PreparedScene(row["prompt"])
    job.scene = row["candidate"]
    job.ready.set()
    then = time.monotonic()
    try:
        result = renderer(
            row["prompt"], row["caption"], STYLE, topic=row["topic"], prepared=job
        )
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        row["render_s"] = elapsed(then)
        error(row, exc, "render")
        return
    row.update(render_s=elapsed(then), flux_prompt=result.flux_prompt)
    row["translated"] = result.flux_prompt != flux_bridge.build_scene(
        row["prompt"], STYLE
    )
    row["total_s"] = round(
        sum(row[k] for k in ("idea_s", "translation_s", "queue_s", "render_s")), 4
    )
    for suffix, data in (("final", result.png), ("flux", result.background)):
        if not data:
            raise RuntimeError("Renderer omitted requested PNG")
        row[suffix + "_sha256"] = hashlib.sha256(data).hexdigest()
        store(
            ROOT
            / (f"{row['index']:03}" + ("-bg" if suffix == "flux" else "") + ".png"),
            data,
        )
    row.update(status="done", finished=now())
    save(row)


def run():
    subprocess.run(["git", "diff", "--quiet", REVISION, "--", *SOURCES], check=True)
    manifest = ROOT / "manifest.json"
    frozen = {
        "revision": REVISION,
        "topics": plan(),
        "target": 100,
        "per_group": PER_GROUP,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if not manifest.exists():
        store(manifest, dict(frozen, started=now()))
    meta = json.loads(manifest.read_text())
    if any(meta[k] != v for k, v in frozen.items()):
        raise RuntimeError("Benchmark definition changed")
    if meta.get("finished"):
        return
    rows = plan()
    for pos, original in enumerate(rows):
        path = ROOT / f"{original['index']:03}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if any(row[k] != v for k, v in original.items()):
                raise RuntimeError("Mismatched row")
            if row["status"] in ("rendering", "drafting"):
                error(row, RuntimeError(), "interrupted")
            rows[pos] = row
    renderers = {
        k: flux_bridge.Flux(os.environ[key], translate=True)
        for k, key in (
            ("primary", "MEMDEX_FLUX_SOCKET"),
            ("reserve", "MEMDEX_FLUX_FALLBACK_SOCKET"),
        )
    }
    jobs = {}
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for row in rows:
                if row.get("status") in ("done", "failed"):
                    continue
                if row["reserve"]:
                    for job in jobs:
                        job.result()
                    jobs.clear()
                    if (
                        sum(
                            r.get("status") == "done" and r["group"] == row["group"]
                            for r in rows
                        )
                        >= PER_GROUP
                    ):
                        continue
                if row.get("status") != "ready" and not draft(row):
                    continue
                enqueued = time.monotonic()
                if len(jobs) == len(renderers):
                    wait(jobs, return_when=FIRST_COMPLETED)
                for job in list(jobs):
                    if job.done():
                        job.result()
                        del jobs[job]
                free = [n for n in renderers if n not in jobs.values()]
                name = next(
                    (n for n in free if renderers[n]._choose(idle_only=True)), free[0]
                )
                jobs[pool.submit(render, row, renderers[name], name, enqueued)] = name
            for job in jobs:
                job.result()
    finally:
        for renderer in renderers.values():
            renderer.close()
    if sum(r.get("status") == "done" for r in rows) != 100:
        raise RuntimeError("Reserve exhausted")
    store(manifest, dict(meta, finished=now()))


if __name__ == "__main__":
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
