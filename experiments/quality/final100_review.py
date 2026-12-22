"""Show minimal prompts to isolated ChatGPT reviewers. Commit votes before comparison."""

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

from experiments.quality.final100_run import ROOT
from experiments.quality.generation_alignment import validate

BLOCKS = ("idea", "final", "flux")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def card(root, row, task):
    if task not in BLOCKS or row["status"] != "done":
        raise ValueError("Not a finished item")
    idx = row["index"]
    out = {"index": idx, "task": task}
    if task != "flux":
        out["topic"] = row["topic"]
    if task != "final":
        out["prompt"] = row["prompt"]
    if task == "idea":
        out["caption"] = row["caption"]
    else:
        suffix = "-bg" if task == "flux" else ""
        path = root / f"{idx:03}{suffix}.png"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row[task + "_sha256"]:
            raise ValueError(f"Image changed for {idx}")
        out["image"] = str(path.resolve())
        out["sha256"] = digest
    data = {k: v for k, v in out.items() if k != "image"}
    out["input"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return out


def path_for(root, idx, task):
    return root / "assistant" / f"{idx:03}-{task}.json"


def check_vote(root, row, task):
    ballot = load(path_for(root, row["index"], task))
    if (
        ballot["model"] != "ChatGPT"
        or ballot["input"] != card(root, row, task)["input"]
    ):
        raise ValueError("Vote from a different experiment")
    result = validate(ballot["result"])
    if len(result["evidence"].split()) > 18:
        raise ValueError("Keep observations to 18 words")
    return result


def allowed(root, idx, task):
    return all(path_for(root, idx, t).is_file() for t in BLOCKS[: BLOCKS.index(task)])


def commit(root, task, votes):
    pending = {}
    for vote in votes:
        idx = vote["index"]
        row = load(root / f"{idx:03}.json")
        if idx != row["index"] or not allowed(root, idx, task):
            raise ValueError("Card not ready")
        stimulus = card(root, row, task)
        if stimulus["input"] != vote["input"]:
            raise ValueError("Mismatched stimulus")
        result = validate(vote["result"])
        if len(result["evidence"].split()) > 18:
            raise ValueError(f"Keep observations to 18 words for {idx}")
        path = path_for(root, idx, task)
        if path.exists() or path in pending:
            raise FileExistsError(path)
        pending[path] = {
            "model": "ChatGPT",
            "input": stimulus["input"],
            "result": result,
        }
    for path, ballot in pending.items():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8"
        ) as file:
            json.dump(ballot, file, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
            os.fchmod(file.fileno(), 0o400)
            os.link(file.name, path)
    return len(pending)


def available(root, task, limit):
    paths = sorted(root.glob("[0-9][0-9][0-9].json"))
    random.Random("memdex-final-100/" + task).shuffle(paths)
    cards = []
    for path in paths:
        idx = int(path.stem)
        if path_for(root, idx, task).exists() or not allowed(root, idx, task):
            continue
        row = load(path)
        if row["status"] == "done":
            cards.append(card(root, row, task))
        if len(cards) == limit:
            break
    return cards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=BLOCKS)
    parser.add_argument("--commit", action="store_true")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.commit:
        print("committed", commit(args.root, args.task, json.load(sys.stdin)))
    else:
        print(
            json.dumps(available(args.root, args.task, args.limit), ensure_ascii=False)
        )
