"""Shorten selected machine queries while keeping distinctive original terms."""

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from experiments.validation5000_queries import WORK, clean
from experiments.validation5000_support import SOURCES, evidence, terms

PROMPT = (
    "Сократи поисковый запрос до 2–3 слов. Сохрани характерный объект, персонажа или цитату. "
    "Используй слова из исходной строки, можно менять падеж. Одной строкой, без пояснений. "
    "Исходная строка: "
)
NEGATION = {"не", "без", "нет", "not", "without", "no", "never"}


def compact(client, row, df, source):
    query = row["query_text"]
    old_terms = terms(query)
    supported = old_terms & evidence(source)
    if len(old_terms) < 2 or not supported:
        return None
    strongest = min(supported, key=lambda term: (df[term], term))
    body = {
        "messages": [
            {"role": "user", "content": PROMPT + json.dumps(query, ensure_ascii=False)}
        ],
        "max_tokens": 17,
        "temperature": 0.05,
        "seed": 20261218,
    }
    try:
        result = (
            client.post("/v1/chat/completions", json=body).raise_for_status().json()
        )
        choice = result["choices"][0]
    except (httpx.HTTPError, KeyError, ValueError):
        return None
    short = (
        clean(choice["message"]["content"])
        if choice["finish_reason"] == "stop"
        else None
    )
    if not short or not 2 <= len(short.split()) <= 3:
        return None
    new_terms = terms(short)
    if not new_terms <= old_terms or len(new_terms) < 2 or strongest not in new_terms:
        return None
    if (set(query.split()) & NEGATION) != (set(short.split()) & NEGATION):
        return None
    if not set(re.findall(r"\d+", query)) <= set(re.findall(r"\d+", short)):
        return None
    kept = len(new_terms & supported)
    support = kept / len(new_terms)
    if support < 0.5 or kept * 2 < len(supported):
        return None
    return {"id": row["target_meme_id"], "from": query, "to": short, "support": support}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=WORK / "compactions.jsonl")
    parser.add_argument("--port", type=int, default=11452)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    rows = pq.read_table(args.dataset / "queries.parquet").to_pylist()
    records = pq.read_table(
        "data/full/indexed.parquet", columns=["id", *SOURCES]
    ).to_pylist()
    sources = {r["id"]: r for r in records}
    df = Counter(term for row in rows for term in terms(row["query_text"]))
    todo = [
        row
        for row in rows
        if not row["visually_reviewed"] and len(row["query_text"].split()) >= 4
    ]
    with (
        httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}", timeout=60, trust_env=False
        ) as client,
        args.output.open("w", encoding="utf-8", buffering=1) as output,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        accepted = 0
        for offset in range(0, len(todo), 128):
            futures = [
                pool.submit(compact, client, row, df, sources[row["target_meme_id"]])
                for row in todo[offset : offset + 128]
            ]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    accepted += 1
            print(
                f"{min(offset + 128, len(todo))}/{len(todo)}, {accepted} shorter queries",
                flush=True,
            )


if __name__ == "__main__":
    main()
