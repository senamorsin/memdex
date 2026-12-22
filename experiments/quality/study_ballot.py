"""One-way blind review. Never import the participant app or read its data here."""

import argparse
import hashlib
import json
import os
import sys
import tempfile

from experiments.quality.generation_alignment import validate
from experiments.quality.generation_study import ROOT, ROUND
from experiments.quality.study_models import TASKS, ready, rows, signature

MODEL = "ChatGPT"


def path_for(root, index, task):
    return root / "assistant" / f"{index:02}-{task}.json"


def stimulus(root, row, task):
    if task not in TASKS or not ready(row, task):
        raise ValueError("Card is not available")
    card = {"index": row["index"], "task": task}
    if task != "flux":
        card["topic"] = row["topic"]
    if task != "final":
        card["prompt"] = row["prompt"]
    if task == "idea":
        card["caption"] = row["caption"]
    else:
        suffix = "-bg" if task == "flux" else ""
        image = root / f"{row['index']:02}{suffix}.png"
        card["image"] = str(image.resolve())
        card["sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    return card


def digest(card):
    return signature({k: v for k, v in card.items() if k != "image"})


def commit(root, row, task, fingerprint, result):
    card = stimulus(root, row, task)
    if digest(card) != fingerprint:
        raise ValueError("The reviewed input changed")
    path = path_for(root, row["index"], task)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = {"model": MODEL, "input": fingerprint, "result": validate(result)}
    # Atomic publication without replacing a vote, even with concurrent writers.
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
        os.fchmod(f.fileno(), 0o400)
        os.link(f.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("ids", type=int, nargs="*")
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    if ROUND not in ("second", "third"):
        parser.error("Use MEMDEX_STUDY=second or MEMDEX_STUDY=third")
    items = {r["index"]: r for r in rows(ROOT)}
    if args.commit:
        for mark in json.load(sys.stdin):
            row = items[mark["index"]]
            commit(ROOT, row, args.task, mark["input"], mark["result"])
            print("Recorded", args.task, row["index"])
        return
    for i in args.ids or items:
        if i not in items or not ready(items[i], args.task):
            continue
        card = stimulus(ROOT, items[i], args.task)
        print(json.dumps({**card, "input": digest(card)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
