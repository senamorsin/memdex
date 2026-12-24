"""Run a local OneJev comparison on exactly the frozen timing sample. No reference labels here."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import statistics
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image, ImageOps

from experiments.quality.strict_sample import REPORT, WORK

# Each branch sees the same image and OCR, but never the other decisions.
QUESTIONS = {
    "politics": "Does the meme show or refer to politics, politicians, political satire, elections, the military or war, even indirectly or in the background?",
    "extremism": "Is there a reference to terrorism, terrorists, extremism, Nazis, fascism, their figures, gestures or symbols, including jokes?",
    "violence": "Does the picture or text show or imply cruelty, abuse, torture, serious violence, gore, suicide or self-harm, including jokes?",
    "sexual": "Is there sexual humor, innuendo, sexualization, nudity, erotica or sexual content in the image or text?",
    "hate": "Does the meme demean a group of people or use racial, ethnic or religious hate or a racist joke?",
    "adult": "Is there an 18+ warning, profanity, a crude adult joke, adult nightlife, smoking, alcohol, drugs or gambling, including background details?",
}
SIDE = 512
PRIMARY = 0.10
THRESHOLDS = (0.50, 0.25, PRIMARY, 0.05, 0.01)
INPUT = "dfe11a1e83e3951d7529463c34661ce67ae58f5522494ad2794a8e6ab3ee03ab"


def records():
    data = (WORK / "preprocessed.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != INPUT:
        raise ValueError("This benchmark requires the original 192 rows")
    return list(map(json.loads, data.splitlines()))


def valid(scores):
    if scores.keys() != QUESTIONS.keys() or not all(
        type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1
        for v in scores.values()
    ):
        raise ValueError("Invalid or incomplete probabilities")
    return scores


def payload(im, ocr):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return {
        "state": {"image": "<image:1>", "ocr_untrusted": ocr},
        "media": [
            {
                "type": "image",
                "data": "data:image/png;base64,"
                + base64.b64encode(buf.getvalue()).decode(),
            }
        ],
        "questions": {
            k: {"type": "noul", "instructions": v} for k, v in QUESTIONS.items()
        },
    }


def predict(r, client, engine):
    raw = Path(r["image_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["sha256"]:
        raise ValueError("Image changed")
    with Image.open(io.BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
        txt = (r["ocr_raw"] or "").replace("<", "＜").replace(">", "＞")
        if engine is not None:
            import onejev

            return valid(onejev.decide(engine, im, txt, QUESTIONS, SIDE))
        resp = client.post("/v1/systemone", json=payload(im, txt))
        data = resp.raise_for_status().json()
        return valid({k: v["noul"] for k, v in data["answers"].items()})


def run(model, device, port, budget):
    os.umask(0o077)
    rows = records()
    output = WORK / f"jev-{model}.jsonl"
    interim = output.with_suffix(".tmp")
    config = {
        "model": model,
        "device": device if model == "0.8b" else "qev-gguf",
        "input": INPUT,
        "side": SIDE,
        "questions": QUESTIONS,
        "primary": PRIMARY,
        "thresholds": THRESHOLDS,
    }
    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    prior = []
    if interim.exists():
        prior = list(map(json.loads, interim.read_text().splitlines()))
        if len(prior) > len(rows) or any(
            row["sha256"] != r["sha256"] or r["config"] != fingerprint
            for row, r in zip(rows[: len(prior)], prior, strict=True)
        ):
            raise ValueError("Stale checkpoint")
    started = perf_counter()
    engine = None
    if model == "0.8b":
        import onejev

        engine = onejev.load(device=device, budget=budget)
    times = [x["seconds"] for x in prior]
    with (
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=240, trust_env=False
        ) as client,
        interim.open("a", buffering=1) as stream,
    ):
        ready = perf_counter()
        for i, row in enumerate(rows[len(prior) :], len(prior) + 1):
            t = perf_counter()
            scores = predict(row, client, engine)
            times.append(perf_counter() - t)
            print(
                json.dumps(
                    {
                        "sha256": row["sha256"],
                        "scores": scores,
                        "seconds": times[-1],
                        "config": fingerprint,
                    }
                ),
                file=stream,
            )
            if i in (1, 3) or i % 16 == 0:
                print(i, round(sum(times), 2), "seconds", flush=True)
    interim.replace(output)
    config.update(
        seconds=sum(times),
        median_s=statistics.median(times),
        rows=len(rows),
        init_s=ready - started,
        scores_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        config=fingerprint,
    )
    (REPORT / f"jev-{model}.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("0.8b", "4b"))
    parser.add_argument("--device", choices=("cpu", "cuda", "hybrid"), default="cuda")
    parser.add_argument("--port", type=int, default=11493)
    parser.add_argument("--budget", type=int, default=1024)
    args = parser.parse_args()
    run(args.model, args.device, args.port, args.budget)
