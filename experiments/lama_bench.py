"""Time a burst of edits over a Unix socket on the 256-image test catalogue.

    python -m experiments.lama_bench --uds run/lama.sock --catalogue catalogue --jobs 8

Times include submission, queueing and polling. Download and verify PNGs afterwards.
"""

import argparse
import asyncio
import io
import json
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image, ImageChops, ImageOps

CASES = (
    (0, (670, 551), (56, 464, 624, 536), "В поисках розетки"),
    (8, (736, 783), (215, 521, 552, 614), "Обоснуй"),
    (67, (564, 564), (279, 24, 433, 143), "Как там проект?"),
    (191, (574, 534), (127, 32, 437, 155), "Кот в панировке"),
)


def samples(catalogue):
    rows = json.loads((catalogue / "records.json").read_text())
    for index, size, box, text in CASES:
        row = rows[index]
        with Image.open(catalogue / "images" / row["image"]) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")
        if original.size != size:
            raise ValueError("Unexpected test catalogue")
        w, h = size
        x, y, r, b = box
        # The editor truncates left and top. Avoid rounding down by one pixel.
        edit = {
            "text": text,
            "left": (x + 0.25) / w,
            "top": (y + 0.25) / h,
            "right": r / w,
            "bottom": b / h,
        }
        yield f"/api/meme/{row['id']}/edits", edit, original, box


def valid_png(data, original, box):
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != original.size:
            return False
        bounds = ImageChops.difference(original, image.convert("RGB")).getbbox()
    if not bounds:
        return False
    x, y, r, b = bounds
    return box[0] <= x < r <= box[2] and box[1] <= y < b <= box[3]


async def burst(client, cases, count):
    async def submit(case):
        response = await client.post(case[0], json=case[1])
        if response.status_code != 202:
            return None
        return "/api/edits/" + response.json()["job"]

    batch = [cases[i % len(cases)] for i in range(count)]
    start = perf_counter()
    paths = await asyncio.gather(*(submit(case) for case in batch))
    pending = {path: case for path, case in zip(paths, batch) if path}
    done = {}
    while pending:
        responses = await asyncio.gather(*(client.get(path) for path in pending))
        elapsed = perf_counter() - start
        for path, response in zip(list(pending), responses):
            state = response.json()["state"] if response.is_success else "failed"
            if state == "done":
                done[path] = (pending.pop(path), round(elapsed * 1000, 1))
            elif state not in ("queued", "running"):
                pending.pop(path)
        if pending:
            if elapsed > 300:
                break
            await asyncio.sleep(0.05)

    wall_ms = round((perf_counter() - start) * 1000, 1)
    timings = []
    for path, ((_, _, original, box), ms) in done.items():
        result = await client.get(path + "/result")
        try:
            if result.is_success and valid_png(result.content, original, box):
                timings.append(ms)
        except OSError:
            pass
    return {
        "jobs": count,
        "failed": count - len(timings),
        "wall_ms": wall_ms,
        "done_ms": timings,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uds", default="run/lama.sock")
    parser.add_argument("--catalogue", type=Path, default=Path("catalogue"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32 or not 0 <= args.warmup <= 32:
        parser.error("Use 1–32 jobs and 0–32 warmup jobs")
    cases = list(samples(args.catalogue))
    transport = httpx.AsyncHTTPTransport(uds=args.uds)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://localhost", timeout=30
    ) as client:
        engine = (await client.get("/api/editor")).raise_for_status().json()
        if args.warmup and (await burst(client, cases, args.warmup))["failed"]:
            raise SystemExit("Warmup failed")
        report = await burst(client, cases, args.jobs)
    print(json.dumps({"engine": engine, **report}, ensure_ascii=False))
    raise SystemExit(int(report["failed"] > 0))


if __name__ == "__main__":
    asyncio.run(main())
