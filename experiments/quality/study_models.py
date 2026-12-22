"""Fixed, human-blind LLM/VLM labels. Only the original stimuli enter each request."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from experiments.quality import generation_alignment as alignment
from experiments.quality.generation_study import ROOT, TOPICS
from src.local_llm import QWEN

MODELS = {"idea": "Qwen3.5-2B", "flux": "Qwen3-VL-4B", "final": "Qwen3-VL-4B"}
TASKS = ("idea", "final", "flux")
VISION = "http://127.0.0.1:11446/v1/chat/completions"


def rows(root):
    available = []
    for i, topic in enumerate(TOPICS, 1):
        try:
            row = json.loads((root / f"{i:02}.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if row.get("index") != i or row.get("topic") != topic:
            raise ValueError(f"Different protocol in row {i}")
        if row.get("prompt") and row.get("caption"):
            available.append(row)
    return available


def ready(row, task):
    return task == "idea" or "render_s" in row


def path_for(root, i, task):
    return root / "machine" / f"{i:02}-{task}.json"


def body_for(root, row, task):
    body = alignment.request(root, row, task)
    body["messages"][0]["content"] += (
        " Сверяй только существенные признаки. Если часть из них есть и часть потеряна, "
        "обязательно выбери 1. Не требуй правдоподобия от абсурдной сцены."
    )
    if task == "idea":
        body["messages"][0]["content"] += " Учитывай и сцену, и подпись вместе."
    if task == "flux":
        body["messages"][0]["content"] += (
            " Проверь, кто что делает и с чем. Одного наличия героя недостаточно."
        )
    return body


def signature(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def label(client, root, row, task):
    path = path_for(root, row["index"], task)
    body = body_for(root, row, task)
    fingerprint = signature(body)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["input"] != fingerprint or saved["model"] != MODELS[task]:
            raise RuntimeError("The study inputs have changed. Use a fresh run.")
        alignment.validate(saved["result"])
        return
    endpoint = QWEN if task == "idea" else VISION
    for attempt in range(3):
        try:
            reply = client.post(endpoint, json=body).raise_for_status().json()
            answer = reply["choices"][0]["message"]["content"]
            result = alignment.validate(json.loads(answer))
            break
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
            if attempt == 2:
                raise
            time.sleep(3)
    temp = path.with_suffix(".tmp")
    alignment.write(
        temp, {"input": fingerprint, "model": MODELS[task], "result": result}
    )
    temp.replace(path)
    print("ready", row["index"], task, flush=True)


def run(root, vision):
    (root / "machine").mkdir(mode=0o700, parents=True, exist_ok=True)
    tasks = ("flux", "final") if vision else ("idea",)
    with httpx.Client(timeout=150, trust_env=False) as client:
        server = VISION if vision else QWEN
        props = client.get(server.split("/v1/")[0] + "/props").raise_for_status().json()
        expected = alignment.MODEL if vision else "Qwen3.5-2B-Q4_K_M.gguf"
        if bool(props["modalities"]["vision"]) != vision or not props[
            "model_path"
        ].endswith(expected):
            raise ValueError("Unexpected local model")
        seen = set()
        deadline = time.monotonic() + 2400
        with ThreadPoolExecutor(max_workers=2 if vision else 1) as pool:
            while len(seen) < len(TOPICS) * len(tasks):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Timed out waiting for generated memes")
                pending = []
                for row in rows(root):
                    for task in tasks:
                        key = (row["index"], task)
                        if key not in seen and ready(row, task):
                            pending.append(pool.submit(label, client, root, row, task))
                            seen.add(key)
                for job in pending:
                    job.result()
                if not pending:
                    time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.root, args.vision)
