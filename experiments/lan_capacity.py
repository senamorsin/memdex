"""Send one synthetic search per user to an isolated local Memdex test instance.

Each run reuses the same 120 queries. There is no warm-up or cache reset between
runs. For independent cold measurements, restart the test instance between runs.
"""

import argparse
import asyncio
import json
import math
import random
import re
from collections import Counter
from time import perf_counter

import httpx

USERS = 120
WINDOW = 30
K = 100
THUMBNAILS = 12
IMAGE_LIMIT = 24
PER_USER = 6
TIMEOUT = 180


def queries():
    situations = (
        "снова не выспался",
        "проспал первую пару",
        "выключил будильник во сне",
        "хочется спать даже после кофе",
        "проснулся за минуту до звонка",
        "сдал все лабы в один день",
        "забыл отчёт дома",
        "лабу приняли с первого раза",
        "нужно защитить лабораторную",
        "преподаватель открыл мой код",
        "дедлайн уже завтра",
        "до сдачи проекта пять минут",
        "срок сдачи перенесли",
        "проект не сохранился",
        "всё заработало перед сдачей",
        "пришла первая зарплата",
        "до зарплаты ещё неделя",
        "зарплата ушла на доставку",
        "наконец пришла премия",
        "после зарплаты проверил баланс",
    )
    prefixes = (
        "",
        "мем про то как ",
        "моя реакция когда ",
        "кот когда ",
        "то чувство когда ",
        "лица друзей когда ",
    )
    values = [p + s for s in situations for p in prefixes]
    random.Random(42).shuffle(values)
    if len(values) != USERS or len(set(values)) != USERS:
        raise ValueError("Expected one unique query per user")
    return values


def distribution(values):
    """Nearest-rank percentiles. Failed requests are reported separately."""
    data = sorted(values)
    if not data:
        return {"n": 0}
    return {
        "n": len(data),
        **{
            f"p{p}": round(data[math.ceil(p * len(data) / 100) - 1], 2)
            for p in (50, 95, 99)
        },
        "max": round(data[-1], 2),
    }


def error_name(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    return type(exc).__name__


async def check_instance(client, mode):
    response = await client.get("/api/info", timeout=10)
    info = response.raise_for_status().json()
    if (
        not isinstance(info, dict)
        or info.get("test_instance") is not True
        or info.get("scope") != "full"
        or type(info.get("count")) is not int
        or info["count"] < 1
    ):
        raise ValueError("Expected test_instance=true, scope=full and a positive count")
    if mode == "candidates" and info.get("fusion") is not True:
        raise ValueError("The candidates mode requires fusion")
    fields = ("scope", "count", "device", "model", "fusion", "rerank")
    return {k: info.get(k) for k in fields}


async def measure(client, mode, scenario, thumbnails):
    info = await check_instance(client, mode)
    window = WINDOW if scenario == "spread" else 0
    errors, image_errors, counts = Counter(), Counter(), Counter()
    client_ms, server_ms, lag_ms, first_page_ms = [], [], [], []
    image_limit = asyncio.Semaphore(IMAGE_LIMIT)
    image_count = 0
    last_response = 0

    async def thumbnail(item, user_limit):
        nonlocal image_count
        path = item.get("thumbnail")
        # Never follow an arbitrary URL or a redirect supplied in a result.
        if not isinstance(path, str) or not re.fullmatch(r"/thumbnail/[\w-]+", path):
            image_errors["invalid_path"] += 1
            return False
        async with user_limit, image_limit:
            try:
                response = (await client.get(path)).raise_for_status()
                if not response.content or not response.headers.get(
                    "content-type", ""
                ).startswith("image/"):
                    image_errors["invalid_image"] += 1
                    return False
            except httpx.HTTPError as exc:
                image_errors[error_name(exc)] += 1
                return False
        image_count += 1
        return True

    async def user(i, query):
        nonlocal last_response
        due = start + i * window / USERS
        await asyncio.sleep(max(0, due - perf_counter()))
        sent = perf_counter()
        lag_ms.append((sent - due) * 1000)
        try:
            response = await client.get(
                "/api/search", params={"q": query, "mode": mode, "k": K}
            )
            data = response.raise_for_status().json()
            received = perf_counter()
            items, ms = data["items"], data["ms"]
            if (
                not isinstance(items, list)
                or len(items) > K
                or not all(isinstance(item, dict) for item in items)
                or type(ms) not in (int, float)
                or not math.isfinite(ms)
                or ms < 0
            ):
                raise ValueError("Invalid response")
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            errors[error_name(exc)] += 1
            return
        finally:
            last_response = perf_counter()
        client_ms.append((received - sent) * 1000)
        server_ms.append(ms)
        counts[len(items)] += 1
        if thumbnails:
            limit = asyncio.Semaphore(PER_USER)
            finished = await asyncio.gather(
                *(thumbnail(item, limit) for item in items[:THUMBNAILS])
            )
            if finished and all(finished):
                first_page_ms.append((perf_counter() - sent) * 1000)

    # Schedule arrivals independently of previous response times.
    values = queries()
    start = perf_counter() + 0.05
    await asyncio.gather(*(user(i, q) for i, q in enumerate(values)))
    elapsed = max(window, last_response - start)
    result = {
        "instance": info,
        "mode": mode,
        "scenario": scenario,
        "arrival_window_s": window,
        "offered_rps": USERS / window if window else None,
        "launch_lag_ms": distribution(lag_ms),
        "elapsed_s": round(elapsed, 4),
        "completed": len(client_ms),
        "completed_rps": round(len(client_ms) / elapsed, 3),
        "errors": errors,
        "client_json_ms": distribution(client_ms),
        "server_ms": distribution(server_ms),
        "result_count_histogram": dict(sorted(counts.items())),
    }
    if thumbnails:
        result["thumbnails"] = {
            "per_user": THUMBNAILS,
            "concurrency_per_user": PER_USER,
            "concurrency_total": IMAGE_LIMIT,
            "completed": image_count,
            "errors": image_errors,
            "search_and_images_ms": distribution(first_page_ms),
            "elapsed_s": round(max(window, perf_counter() - start), 4),
        }
    return result


async def benchmark(port, mode, scenario, thumbnails, uds=None):
    limits = httpx.Limits(max_connections=USERS + IMAGE_LIMIT)
    if uds is None:
        if type(port) is not int or not 1 <= port <= 65535 or port == 8731:
            raise ValueError("Choose a test instance port other than 8731")
        base_url = f"http://127.0.0.1:{port}"
    else:
        if port is not None or not uds or "://" in uds:
            raise ValueError("Choose a local Unix socket path without a port")
        base_url = "http://127.0.0.1"
    modes = ("auto", "candidates") if mode == "both" else (mode,)
    scenarios = ("spread", "burst") if scenario == "both" else (scenario,)
    report = {
        "transport": "uds" if uds else "loopback",
        "users_per_run": USERS,
        "k": K,
        "timeout_s": TIMEOUT,
        "runs": [],
    }
    async with httpx.AsyncClient(
        base_url=base_url,
        trust_env=False,
        follow_redirects=False,
        transport=httpx.AsyncHTTPTransport(uds=uds, limits=limits, trust_env=False),
        timeout=TIMEOUT,
    ) as client:
        for m in modes:
            for s in scenarios:
                report["runs"].append(await measure(client, m, s, thumbnails))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--port", type=int, help="Local test port, excluding 8731")
    target.add_argument("--uds", help="Path to a private Unix socket")
    parser.add_argument("--mode", choices=("auto", "candidates", "both"), default="auto")
    parser.add_argument(
        "--scenario", choices=("spread", "burst", "both"), default="both"
    )
    parser.add_argument(
        "--thumbnails", action="store_true", help="Fetch the first 12 grid previews"
    )
    args = parser.parse_args()
    try:
        report = asyncio.run(benchmark(**vars(args)))
    except (ValueError, httpx.HTTPError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
