"""Private, resumable screening and short search captions for local collections."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from time import perf_counter

import httpx
import pyarrow.parquet as pq

from experiments.quality.context import digest
from experiments.quality.judge import VERIFY
from src import moderation, post_screen
from src.content_filter import CATEGORIES, classify_content, text_signals
from src.vlm import encode_image

ROOT = Path("data/final")
LOG = Path("results/final")
URL = "http://127.0.0.1:11451"
MODEL = "3a859c4dca6883593e389a08987f04762f2a374d475cabc1538360473a72b1da"
SIDE = 448
PROMPT = (
    VERIFY
    + """
Добавь поле caption — 3–6 русских слов о видимом сюжете, без имён и контактов. Порядок полей: clear, maybe, caption."""
)
LABELS = {
    "type": "array",
    "items": {"type": "string", "enum": list(CATEGORIES)},
    "maxItems": 9,
}
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "check",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "clear": LABELS,
                "maybe": LABELS,
                "caption": {"type": "string"},
            },
            "required": ["clear", "maybe", "caption"],
            "additionalProperties": False,
        },
    },
}
OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "max_tokens": 64,
    "cache_prompt": True,
    "response_format": FORMAT,
    "repeat_penalty": 1.0,
}


def precheck(row):
    if (
        row["status"] != "ok"
        or row["vision_status"] != "ok"
        or row["sha256"] != row["id"]
    ):
        return "input"
    v = row["vision"]
    if len(v) != 5 or any(not 0 <= x <= 1 for x in v) or abs(sum(v) - 1) > 1e-3:
        return "vision"
    status = row["ocr_status"]
    text = row.get("ocr_raw")
    if (
        status not in ("ok", "no_text")
        or status == "ok"
        and (not text or not 0.55 <= (row["ocr_confidence"] or 0) <= 1.001)
    ):
        return "ocr"
    old = moderation.classify(row, v)
    if old["adult"] or old["review"] or old["risk_score"] >= 0.40:
        return "primary"
    if text_signals(text) or post_screen.additional_signals(text):
        return "text"
    return None


def key_for(row):
    return hashlib.sha256(
        json.dumps([row["sha256"], row.get("ocr_raw")]).encode()
    ).hexdigest()


def parse(response):
    item = response["choices"][0]
    value = json.loads(item["message"]["content"])
    if (
        item["finish_reason"] != "stop"
        or response.get("truncated")
        or not isinstance(value, dict)
        or set(value) != {"clear", "maybe", "caption"}
    ):
        raise ValueError("Incomplete review")
    for field in ("clear", "maybe"):
        if not isinstance(value[field], list) or any(
            t not in CATEGORIES for t in value[field]
        ):
            raise ValueError("Invalid flag")
    caption = value["caption"]
    if not isinstance(caption, str) or len(caption.strip()) < 3:
        raise ValueError("Missing caption")
    digits = "".join(
        "2" if k in value["clear"] else "1" if k in value["maybe"] else "0"
        for k in CATEGORIES
    )
    return {"levels": digits, "caption": caption.strip()}


def decide(row, result):
    key = row["sha256"]
    if (
        result.get("fingerprint") != key_for(row)
        or not re.fullmatch(r"[012]{9}", result.get("levels", ""))
        or not result.get("caption")
    ):
        raise ValueError("Missing or stale image review")
    judged = {
        "ok": True,
        "id": key,
        "sha256": key,
        **dict(zip(CATEGORIES, map(int, result["levels"]), strict=True)),
    }
    enriched = {**row, "caption": result["caption"], "vlm_status": "ok"}
    fresh = classify_content(
        enriched, moderation.classify(enriched, row["vision"]), judged
    )
    return post_screen.restrict(fresh, row.get("ocr_raw"))


def predict(client, row):
    if digest(row["image_path"]) != row["sha256"]:
        raise ValueError("Image changed since inventory")
    picture = encode_image(row["image_path"], SIDE)
    parts = [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + picture},
        },
        {
            "type": "text",
            "text": "OCR "
            + json.dumps((row["ocr_raw"] or "")[:320], ensure_ascii=False),
        },
    ]
    payload = {
        **OPTIONS,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": parts},
        ],
    }
    result = {"id": row["id"], "fingerprint": key_for(row)}
    for _ in range(2):
        try:
            response = (
                client.post("/v1/chat/completions", json=payload)
                .raise_for_status()
                .json()
            )
            return {**result, **parse(response)}
        except (ValueError, httpx.HTTPError):
            continue
    return {**result, "error": True}


def location():
    cfg = [PROMPT, OPTIONS, SIDE, MODEL]
    tag = hashlib.sha256(json.dumps(cfg).encode()).hexdigest()[:20]
    return ROOT / f"screen_{tag}.jsonl"


def reviewed():
    path = location()
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return {
            r["id"]: r for line in f if line.endswith(b"\n") and (r := json.loads(line))
        }


def run(staging=False, limit=None):
    os.umask(0o077)
    records = ROOT / "input" / ("staging.parquet" if staging else "records.parquet")
    rows = pq.read_table(records).to_pylist()
    cache = reviewed()
    pending = [
        r
        for r in rows
        if not precheck(r) and cache.get(r["id"], {}).get("fingerprint") != key_for(r)
    ]
    print("Queue", len(pending), "cached", len(cache), flush=True)
    if limit is not None:
        pending = pending[:limit]
    start = perf_counter()
    with httpx.Client(base_url=URL, trust_env=False, timeout=180) as client:
        props = client.get("/props").raise_for_status().json()
        if not props["modalities"]["vision"] or not props["model_path"].endswith(MODEL):
            raise ValueError("Wrong vision server")
        workers = props["total_slots"]
        stats = Counter()
        with (
            ThreadPoolExecutor(workers) as pool,
            location().open("a", buffering=1) as out,
        ):
            for batch in batched(pending, workers * 8):
                for result in pool.map(lambda row: predict(client, row), batch):
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stats[
                        "error"
                        if result.get("error")
                        else "clear"
                        if result["levels"] == "0" * 9
                        else "hold"
                    ] += 1
                print(
                    stats.total(),
                    len(pending),
                    dict(stats),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
                if stats["error"] > max(5, stats.total() * 0.02):
                    raise ValueError("Check review format or service")
    print("Completed", len(pending), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--staging", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    run(args.staging, args.limit)
