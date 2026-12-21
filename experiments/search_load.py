"""Time a single concurrent burst against a local Memdex service or SSH tunnel.

    python experiments/search_load.py --uds run/memdex.sock
    python experiments/search_load.py --port 18731 --images samples --image-count 40

The second command sends 160 text searches and 40 image uploads. There is no
warm-up. Change --seed between bursts to vary queries and image selection.
"""

import argparse
import asyncio
import io
import json
import math
import random
import ssl
from collections import Counter
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

import httpx


def queries():
    subjects = (
        "рыжий кот",
        "пёс в очках",
        "сонный студент",
        "друг",
        "хомяк",
        "енот",
        "директор",
        "школьник",
        "пингвин",
        "программист",
        "попугай",
        "дедушка",
        "грустный клоун",
        "какой-то парень",
        "медведь",
        "ёжик",
        "сосед",
        "мышонок",
        "курьер",
        "тигр",
        "футболист",
        "лягушонок",
        "снеговик",
        "оленёнок",
    )
    actions = (
        "смотрит в окно",
        "проспал экзамен",
        "улыбается",
        "ждёт зарплату",
        "лежит на диване",
        "ест пиццу",
        "забыл пароль",
        "на фоне заката",
        "в панике",
        "пьёт кофе",
        "уставший после работы",
        "играет на гитаре",
        "за компьютером",
        "плачет от счастья",
        "в автобусе",
        "выбирает подарок",
        "в понедельник утром",
        "потерял телефон",
        "на уроке",
        "бежит по снегу",
        "в отпуске",
        "с букетом цветов",
        "танцует",
        "в наушниках",
    )
    prefixes = ("", "мем где ", "когда ", "картинка где ")
    return [p + s + " " + a for p in prefixes for s in subjects for a in actions]


def images(paths, count, rng):
    """Prepare browser-sized uploads before timing. Cycle if the sample is small."""
    if not count:
        return []
    from PIL import Image, ImageOps

    candidates = set()
    for path in paths:
        if path.is_dir():
            candidates.update(
                f
                for f in path.rglob("*")
                if f.is_file()
                and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
        else:
            candidates.add(path)
    if not candidates:
        raise ValueError("No JPEG, PNG or WebP images found")
    uploads = []
    for path in rng.sample(sorted(candidates), min(count, len(candidates))):
        with Image.open(path) as image:
            image.thumbnail((96, 96), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(buf, "JPEG", quality=88)
            uploads.append(buf.getvalue())
    return [uploads[i % len(uploads)] for i in range(count)]


def percentiles(values):
    """Nearest-rank percentiles, in milliseconds."""
    values = sorted(values)
    if not values:
        return None
    return {
        **{
            f"p{p}": round(values[math.ceil(p * len(values) / 100) - 1], 3)
            for p in (50, 95, 99)
        },
        "max": round(values[-1], 3),
    }


def validate(response, k):
    if not response.is_success:
        raise ValueError(f"http_{response.status_code}")
    try:
        result = response.json()
    except ValueError:
        raise ValueError("invalid_json") from None
    items = result.get("items") if isinstance(result, dict) else None
    if not isinstance(items, list) or not 1 <= len(items) <= k:
        raise ValueError("invalid_item_count")
    ids = [row.get("id") for row in items if isinstance(row, dict)]
    if (
        len(ids) != len(items)
        or not all(isinstance(key, str) and key.strip() for key in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("invalid_item_ids")
    ms = result.get("ms")
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
        raise ValueError("invalid_ms")
    if "fallback" in result and not isinstance(result["fallback"], bool):
        raise ValueError("invalid_fallback")
    return len(items), ms, result.get("fallback")


def summarize(samples):
    errors, fallback, counts = Counter(), Counter(), Counter()
    latency, server, burst = [], [], []
    for lag_ms, elapsed_ms, result in samples:
        if isinstance(result, str):
            errors[result] += 1
            continue
        n, ms, used_fallback = result
        fallback[{True: "true", False: "false", None: "missing"}[used_fallback]] += 1
        counts[n] += 1
        latency.append(elapsed_ms)
        server.append(ms)
        burst.append(lag_ms + elapsed_ms)
    return {
        "requests": len(samples),
        "completed": len(latency),
        "errors": errors,
        "fallback": fallback,
        "over_1s": sum(ms >= 1000 for ms in latency),
        "client_ms": percentiles(latency),
        "server_ms": percentiles(server),
        "from_burst_start_ms": percentiles(burst),
        "result_counts": dict(sorted(counts.items())),
    }


async def benchmark(args, texts, uploads, rng):
    base = f"http://127.0.0.1:{args.port}" if args.port else "http://127.0.0.1"
    # Separate pools emulate independent clients. A shared HTTPX pool spends
    # most of its time rescanning idle sockets when 200 responses finish together.
    context = ssl.create_default_context()
    async with AsyncExitStack() as stack:
        clients = []
        for _ in range(args.users):
            transport = httpx.AsyncHTTPTransport(
                uds=args.uds, verify=context, trust_env=False
            )
            clients.append(
                await stack.enter_async_context(
                    httpx.AsyncClient(
                        base_url=base,
                        transport=transport,
                        timeout=args.timeout,
                        trust_env=False,
                    )
                )
            )
        jobs = [
            (
                "text",
                clients[0].build_request(
                    "GET",
                    "/api/search",
                    params={"q": q, "k": args.k, "mode": args.mode, "grid": args.grid},
                ),
            )
            for q in texts
        ] + [
            (
                "image",
                clients[0].build_request(
                    "POST",
                    "/api/search/image",
                    params={"k": args.k, "grid": args.grid},
                    headers={"Content-Type": "image/jpeg"},
                    content=body,
                ),
            )
            for body in uploads
        ]
        rng.shuffle(jobs)

        async def send(client, kind, request):
            sent = perf_counter()
            try:
                # send() reads the complete body by default. Delay JSON parsing
                # until every request finishes to avoid stalling the event loop.
                result = await client.send(request)
            except httpx.HTTPError as exc:
                result = type(exc).__name__
            return kind, sent, perf_counter(), result

        tasks = [
            asyncio.create_task(send(client, *job))
            for client, job in zip(clients, jobs, strict=True)
        ]
        start = perf_counter()
        responses = await asyncio.gather(*tasks)

    samples = {"text": [], "image": []}
    for kind, sent, end, result in responses:
        if isinstance(result, httpx.Response):
            try:
                result = validate(result, args.k)
            except ValueError as exc:
                result = str(exc)
        samples[kind].append(((sent - start) * 1000, (end - sent) * 1000, result))
    combined = samples["text"] + samples["image"]
    report = {
        "transport": "uds" if args.uds else "loopback",
        "mode": args.mode,
        "k": args.k,
        "grid": args.grid,
        "seed": args.seed,
        "unique_images": len(set(uploads)),
        "duration_s": round(max(end for _, _, end, _ in responses) - start, 6),
        "launch_lag_ms": percentiles(row[0] for row in combined),
        **summarize(combined),
    }
    if texts and uploads:
        report["by_type"] = {key: summarize(rows) for key, rows in samples.items()}
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--port", type=int, help="Local port on 127.0.0.1")
    target.add_argument("--uds", help="Path to a local Unix socket")
    parser.add_argument(
        "--users", type=int, default=200, help="Total concurrent requests"
    )
    parser.add_argument("--mode", default="auto", help="Mode for text searches")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument(
        "--grid", action="store_true", help="Request the compact browser payload"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--timeout", type=float, default=120, help="HTTP timeout in seconds"
    )
    parser.add_argument(
        "--images", type=Path, nargs="+", help="Image files or directories"
    )
    parser.add_argument(
        "--image-count",
        type=int,
        help="Uploads within --users (default all if --images)",
    )
    args = parser.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535 or args.uds == "":
        parser.error("Choose a valid local port or socket path")
    if args.users < 1 or not 1 <= args.k <= 100 or not 0 < args.timeout < math.inf:
        parser.error("Use positive users and timeout, k from 1 to 100")
    count = args.image_count
    if count is None:
        count = args.users if args.images else 0
    if not 0 <= count <= args.users or (count and not args.images):
        parser.error("Use --images and an --image-count between 0 and --users")
    choices = queries()
    if args.users - count > len(choices):
        parser.error(f"At most {len(choices)} unique text searches are available")
    rng = random.Random(args.seed)
    texts = rng.sample(choices, args.users - count)
    try:
        uploads = images(args.images, count, rng)
        report = asyncio.run(benchmark(args, texts, uploads, rng))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
