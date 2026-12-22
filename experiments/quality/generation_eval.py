"""Small end-to-end benchmark of Memdex's first unedited meme per topic."""

import argparse
import base64
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from src import flux_bridge, meme_ideas

TOPICS = (
    "Дедлайн",
    "Первая пара",
    "Кот-босс",
    "Пароль от Wi-Fi",
    "Забытый микрофон",
    "Обновление на 99%",
    "Сосед с дрелью",
    "Пятый будильник",
    "Пакет с пакетами",
    "Голубь на собеседовании",
    "Чайник интроверт",
    "Пельмени в космосе",
)
ROOT = Path("results/generation_eval")
STYLE = "comic"


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def timed(function, *args, **kwargs):
    start = time.monotonic()
    value = function(*args, **kwargs)
    return value, round(time.monotonic() - start, 2)


def read_row(path, index, topic):
    row = json.loads(path.read_text(encoding="utf-8"))
    if (row["index"], row["topic"], row["style"]) != (index, topic, STYLE):
        raise ValueError(f"Different protocol in {path}")
    return row


def make_draft(root, index, topic):
    path = root / f"{index:02}.json"
    if path.exists():
        return read_row(path, index, topic)
    row = {"index": index, "topic": topic, "style": STYLE}
    try:
        draft, seconds = timed(meme_ideas.draft, topic)
        row.update(draft, idea_s=seconds)
    except (RuntimeError, ValueError) as exc:
        row["error"] = "draft:" + type(exc).__name__
    write(path, row)
    print(index, row.get("error", "drafted"), flush=True)
    return row


def generate(root=ROOT):
    import httpx

    renderer = flux_bridge.configured()
    if not renderer:
        raise RuntimeError("Start the Memdex FLUX worker and set MEMDEX_FLUX_SOCKET")
    root.mkdir(parents=True, exist_ok=True)
    try:
        if not renderer.available:
            raise RuntimeError("FLUX unavailable")
        with ThreadPoolExecutor(max_workers=1) as pool:
            jobs = [
                pool.submit(make_draft, root, i, t) for i, t in enumerate(TOPICS, 1)
            ]
            for job in jobs:
                row = job.result()
                if "render_s" in row or "error" in row:
                    continue
                i = row["index"]
                try:
                    # These fixed topics use the standard scene with no reference or pose.
                    row["flux_prompt"] = flux_bridge.build_scene(row["prompt"], STYLE)
                    output, seconds = timed(
                        renderer,
                        row["prompt"],
                        row["caption"],
                        STYLE,
                        topic=row["topic"],
                    )
                    (root / f"{i:02}.png").write_bytes(output.png)
                    if output.background:
                        (root / f"{i:02}-bg.png").write_bytes(output.background)
                    row["render_s"] = seconds
                except (RuntimeError, ValueError, httpx.HTTPError) as exc:
                    row["error"] = "render:" + type(exc).__name__
                    if isinstance(exc, httpx.HTTPStatusError):
                        row["http_status"] = exc.response.status_code
                write(root / f"{i:02}.json", row)
                print(i, "render", row.get("render_s", row.get("error")), flush=True)
    finally:
        renderer.close()


def completed(root):
    """Report all attempted topics. Never analyze a truncated run as complete."""
    rows = []
    failures = {}
    for i, topic in enumerate(TOPICS, 1):
        path = root / f"{i:02}.json"
        row = read_row(path, i, topic)
        if "error" in row:
            failures[i] = row["error"]
        elif "render_s" in row and (root / f"{i:02}.png").is_file():
            rows.append(row)
        else:
            raise ValueError(f"Unfinished run at {path}")
    if not rows:
        raise ValueError(f"No successful generations: {failures}")
    print(f"{len(rows)}/{len(TOPICS)} rendered. Failures: {failures}")
    for row in rows:
        if row.get("previous_attempts"):
            print(f"Recovered #{row['index']} after {row['previous_attempts']}")
    for key in ("idea_s", "render_s"):
        print(f"Median {key} among successes: {median(r[key] for r in rows):.2f}")
    return rows


def pairings(rows):
    """Use every caption once as a control. Balance which side shows the original."""
    n = len(rows)
    if n < 2:
        raise ValueError("Need at least two memes for the caption control")
    sides = ["a", "b"] * (n // 2) + ["a"] * (n % 2)
    random.Random(20261222).shuffle(sides)
    offset = max(1, (n - 1) // 2)
    for position, row in enumerate(rows):
        other = rows[(position + offset) % n]
        if row["caption"].strip() == other["caption"].strip():
            raise ValueError("Identical captions in a control pair")
        yield row, other, sides[position]


def controls(root, rows):
    """Compose the same backgrounds twice, changing only the caption."""
    folder = root / "pairs"
    folder.mkdir(exist_ok=True)
    screen, font = flux_bridge.Screen(), flux_bridge.font_path()
    key = []
    for row, other, side in pairings(rows):
        i = row["index"]
        bg = (root / f"{i:02}-bg.png").read_bytes()
        original = (root / f"{i:02}.png").read_bytes()
        if flux_bridge.compose(bg, row["caption"], screen, font).png != original:
            raise ValueError(f"Could not reproduce original meme {i}")
        control = flux_bridge.compose(bg, other["caption"], screen, font).png
        for label in "ab":
            data = original if label == side else control
            (folder / f"{i:02}{label}.png").write_bytes(data)
        key.append({"index": i, "original": side, "donor": other["index"]})
    write(root / "answer_key.json", key)
    return key


def diagnose(root, rows):
    """Test raw v2 humor ranking out of domain. No probability interpretation."""
    import numpy as np

    from src.mistral_mm import MistralEncoder

    key = controls(root, rows)
    paths = [
        root / "pairs" / f"{p['index']:02}{label}.png" for p in key for label in "ab"
    ]
    with np.load("results/quality_v2/weights.npz", allow_pickle=False) as weights:
        coef = weights["funny/mistral_image"]
    features = MistralEncoder().encode_images(paths, batch=1)
    # The intercept cancels in each within-image difference.
    scores = (features @ coef).reshape(-1, 2)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Invalid v2 scores")
    for pair, (a, b) in zip(key, scores, strict=True):
        pair["original_minus_control"] = float(
            a - b if pair["original"] == "a" else b - a
        )
    write(root / "v2.json", key)
    wins = sum(p["original_minus_control"] > 0 for p in key)
    ties = sum(p["original_minus_control"] == 0 for p in key)
    print(f"v2 preferred the original in {wins}/{len(key)} pairs, {ties} ties")


def run_id(root, rows):
    """Bind the votes to the actual images, even across reruns of the same topics."""
    digest = hashlib.sha256()
    for row in rows:
        i = row["index"]
        digest.update(f"{i:02}".encode())
        digest.update(hashlib.sha256((root / f"{i:02}.png").read_bytes()).digest())
    return digest.hexdigest()


def ballot(root, rows):
    template = (
        Path(__file__).with_name("generation_ballot.html").read_text(encoding="utf-8")
    )
    memes = []
    for row in rows:
        i = row["index"]
        src = base64.b64encode((root / f"{i:02}.png").read_bytes()).decode("ascii")
        memes.append({"index": i, "src": "data:image/png;base64," + src})
    html = template.replace("__RUN_ID__", run_id(root, rows))
    html = html.replace("__MEMES_JSON__", json.dumps(memes))
    (root / "ballot.html").write_text(html, encoding="utf-8")


def tally(files, run, indices):
    """Require one complete anonymous export per participant."""
    if not files or len({p.resolve() for p in files}) != len(files):
        raise ValueError("Supply each participant's ballot file once")
    counts = {i: {"funny": 0, "share": 0} for i in indices}
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("run") != run:
            raise ValueError(f"Unexpected ballot version or run in {path}")
        pending = set(indices)
        for vote in data["votes"]:
            i = vote["index"]
            if type(i) is not int or i not in pending:
                raise ValueError(f"Repeated or unknown meme in {path}")
            pending.remove(i)
            for k in ("funny", "share"):
                if not isinstance(vote[k], bool):
                    raise TypeError(f"Invalid {k} in {path}")
                counts[i][k] += vote[k]
        if pending:
            raise ValueError(f"Missing memes in {path}")
    return {
        "run": run,
        "participants": len(files),
        "yes": counts,
        "majority": {
            k: sum(c[k] * 2 > len(files) for c in counts.values())
            for k in ("funny", "share")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("generate", "controls", "diagnose", "ballot"):
        actions.add_parser(name)
    actions.add_parser("tally").add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    root = args.root
    if args.action == "generate":
        generate(root)
        return
    rows = completed(root)
    if args.action == "tally":
        result = tally(args.files, run_id(root, rows), [r["index"] for r in rows])
        write(root / "human.json", result)
        print(json.dumps(result, indent=2))
    else:
        {"controls": controls, "diagnose": diagnose, "ballot": ballot}[args.action](
            root, rows
        )


if __name__ == "__main__":
    main()
