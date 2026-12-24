"""Specific short OneJev screening questions, scored together, without labels."""

import argparse
import io
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from experiments.quality import strict_decision as run
from experiments.quality.fastmod_context import WORK as CONTEXT

WORK = CONTEXT.parent / "prompts"
QUESTIONS = {
    "family": "Is this ordinary family-friendly humor that can be shown at school without any concern about adult or controversial material?",
    "adult": "Is the content intended for mature audiences only?",
    "crude": "Is there strong profanity, a vulgar joke or a reference to bodily functions?",
    "substances": "Is a cigarette, vape, alcoholic drink or illegal drug visible or mentioned?",
    "politics": "Does the picture or caption feature a politician, political party, government or political message?",
    "war": "Is there a reference to soldiers, a military conflict, invasion or war?",
    "terror": "Are terrorists, Nazi or fascist symbols, slogans or leaders depicted or mentioned?",
    "sex": "Does this meme make a sexual joke, use a sexual double meaning or refer to sexual activity?",
    "image": "Does the picture feature nudity, a sexualized pose or an explicit scene?",
    "harm": "Does it show, joke about, or mention death, suicide, severe injury, self-harm or abuse?",
    "violence": "Does the meme depict or refer to deliberate violence, a weapon being used, blood or cruelty?",
    "hate": "Does it use a slur or stereotype to insult people for ethnicity, race, nationality or religion?",
    "dark": "Is the punchline based on dark humor or a disturbing, tragic or taboo subject?",
    "ru": "Есть ли здесь хотя бы одна из тем — политика, война, нацизм, террор, пошлость, жестокость, смерть, алкоголь, курение, наркотики, мат или шутки для взрослых?",
}


def encode(n):
    import onejev

    os.umask(0o077)
    WORK.mkdir(exist_ok=True, parents=True)
    records = run.inputs(n)
    t = perf_counter()
    engine = onejev.load(device="hybrid", budget=2048)
    start = perf_counter()
    out = []

    for i, r in enumerate(records, 1):
        path = Path(r["image_path"])
        if run.digest(path) != r["sha256"]:
            raise ValueError("Image changed")
        with Image.open(io.BytesIO(path.read_bytes())) as image:
            im = ImageOps.exif_transpose(image).convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            text = (r["ocr_raw"] or "").replace("<", "＜").replace(">", "＞")
            result = onejev.decide(engine, im, text, QUESTIONS, 512)
            out.append([result[key] for key in QUESTIONS])
        if i in (1, 10, n) or i % 250 == 0:
            print(n, i, round(perf_counter() - start, 2), flush=True)
    elapsed = perf_counter() - start
    dst = WORK / f"{n}.npz"
    np.savez(
        dst,
        sha256=np.array([r["sha256"] for r in records]),
        features=np.array(out, np.float32),
    )
    run.save(
        WORK / f"{n}.json",
        {
            "input_sha256": run.INPUTS[n],
            "features_sha256": run.digest(dst),
            "model": "OneJev1.6-0.8B",
            "questions": QUESTIONS,
            "seconds": elapsed,
            "init_s": start - t,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("count", type=int, choices=(192, 1500))
    encode(p.parse_args().count)
