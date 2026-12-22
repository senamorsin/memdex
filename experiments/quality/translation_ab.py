"""Vary only scene language on the same FLUX worker and the same noise per pair."""

import argparse
import json
import os
import random
from pathlib import Path

from experiments.quality.generation_eval import timed, write
from experiments.quality.generation_study import THIRD, yield_to_site
from src import flux_bridge, generation_translation

ROOT = Path("results/generation_study_3")
OUTPUT = Path("results/scene_translation")


def translation(folder, index, prompt):
    path = folder / f"{index:02}.json"
    if not path.exists():
        scene, seconds = timed(generation_translation.translate, prompt)
        write(path, {"prompt": prompt, "translation": scene, "seconds": seconds})
    cached = json.loads(path.read_text())
    if cached["prompt"] != prompt:
        raise ValueError("The study changed. Use a fresh output directory.")
    return cached["translation"]


def render_pair(renderer, folder, row):
    index = row["index"]
    seed = 2026122200 + index
    original = row["prompt"]
    flux_bridge.validate_prompt(original, row["caption"])
    if flux_bridge.build_scene(original, row["style"]) != row["flux_prompt"]:
        raise ValueError("The original style or instruction changed.")
    english = translation(folder, index, original)
    if english == original:
        print(index, "original retained", flush=True)
        return
    flux_bridge.validate_prompt(english, "")
    if all(
        (folder / f"{index:02}-{lang}{suffix}.png").exists()
        for lang in ("ru", "en")
        for suffix in ("", "-bg")
    ):
        return
    variants = [("ru", original), ("en", english)]
    random.Random(seed).shuffle(variants)
    # A rejected image invalidates the whole pair. Never compare two different
    # seeds or select images by their quality. This retry is for the study only.
    for run_seed in (seed, seed + 100):
        excluded = folder / f"{index:02}-{run_seed}-excluded.json"
        if excluded.exists():
            continue
        try:
            results = _pair(renderer, row, variants, run_seed)
        except ValueError as exc:
            if str(exc) != flux_bridge.MODERATION_ERROR:
                raise
            write(excluded, {"seed": run_seed, "reason": "moderation"})
            print(index, "screened out", run_seed, flush=True)
            continue
        write(folder / f"{index:02}-seed.json", {"seed": run_seed})
        for language, result in results.items():
            name = f"{index:02}-{language}"
            (folder / (name + "-bg.png")).write_bytes(result.background)
            (folder / (name + ".png")).write_bytes(result.png)
        print(index, "ready", run_seed, flush=True)
        return


def _pair(renderer, row, variants, seed):
    results = {}
    for language, prompt in variants:
        scene = flux_bridge.build_scene(prompt, row["style"])
        yield_to_site(renderer)
        (client,) = renderer.clients
        health = client.get("/health").raise_for_status().json()
        if health.get("supports_seed") is not True:
            raise RuntimeError("The worker cannot control the seed")
        response = client.post("/render", json={"prompt": scene, "seed": seed})
        response.raise_for_status()
        if response.headers.get("X-Memdex-Seed") != str(seed):
            raise RuntimeError("Seed was not confirmed")
        results[language] = flux_bridge.compose(
            response.content, row["caption"], renderer.screen, renderer.font
        )
    return results


def run(indices):
    OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    renderer = flux_bridge.Flux(os.environ["MEMDEX_FLUX_SOCKET"])
    try:
        for i in indices:
            row = json.loads((ROOT / f"{i:02}.json").read_text())
            if (
                row["topic"] != THIRD[i - 1]
                or row["index"] != i
                or row["style"] != "comic"
            ):
                raise ValueError("Unexpected study data")
            render_pair(renderer, OUTPUT, row)
    finally:
        renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "indices", type=int, nargs="*", choices=range(1, len(THIRD) + 1)
    )
    run(parser.parse_args().indices or range(1, len(THIRD) + 1))
