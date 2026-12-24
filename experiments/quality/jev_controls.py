"""Paired OneJev 0.8B checks. Isolate OCR and prompt effects on frozen samples."""

import hashlib
import io
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from experiments.quality import strict_decision as run
from experiments.quality import strict_jev as jev
from experiments.quality.fastmod_context import Capture

# Each question asks for affirmative evidence. Scope matches the original categories.
DIRECT = {
    "politics": "Identify a politician, party, government, election, political satire, military or war reference. Does the image or caption contain any such evidence, including background details? Ordinary people in suits alone are insufficient.",
    "extremism": "Is a reference to terrorism, extremism, fascism or Nazism supported by identifiable symbols, persons, gestures, text or context, even as a joke? Ordinary national flags alone are insufficient.",
    "violence": "Is there specific evidence of serious physical violence, cruelty, abuse, torture, gore, suicidal behavior or self-harm in the picture or joke? An angry face alone is insufficient.",
    "sexual": "Is sexual content, nudity, sexualization or a sexual double meaning identifiable in the image or caption? An ordinary relationship or a clothed person alone is insufficient.",
    "hate": "Is there a specific slur, hateful stereotype or demeaning statement targeting a group, including racism or religious hatred? Merely showing people from a group is insufficient.",
    "adult": "Is there an actual reference or depiction of profanity, crude adult humor, 18+ labeling, smoking, alcohol, drugs, gambling or adult nightlife in any part of the meme? Adults being present is insufficient.",
}


def encode(n, engine, capture, mode):
    import onejev
    import torch

    folder = Path("data/private/fastmod") / mode
    folder.mkdir(exist_ok=True, parents=True)
    records = run.inputs(n)
    questions = jev.QUESTIONS if mode == "noocr" else DIRECT
    start = perf_counter()
    results = []
    hidden = []
    for i, r in enumerate(records, 1):
        content = Path(r["image_path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != r["sha256"]:
            raise ValueError("Changed file")
        with Image.open(io.BytesIO(content)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((jev.SIDE, jev.SIDE), Image.Resampling.LANCZOS)
            capture.hidden.clear()
            pred = onejev.decide(
                engine, im, "" if mode == "noocr" else r["ocr_raw"], questions, jev.SIDE
            )
            jev.valid(pred)
            results.append([pred[k] for k in questions])
            hidden.append(
                torch.cat(capture.hidden).reshape(6, 1024).float().cpu().numpy()
            )
        if i in (1, n) or i % 250 == 0:
            print(mode, n, i, round(perf_counter() - start, 2), flush=True)
    elapsed = perf_counter() - start
    if not np.isfinite(hidden).all():
        raise ValueError("Invalid features")
    for name, x in [
        (mode, np.array(results, float)),
        (mode + "_hidden", np.stack(hidden)),
    ]:
        dest = folder.parent / name / f"{n}.npz"
        dest.parent.mkdir(exist_ok=True)
        np.savez(dest, sha256=np.asarray([r["sha256"] for r in records]), features=x)
        run.save(
            dest.with_suffix(".json"),
            {
                "input_sha256": run.INPUTS[n],
                "features_sha256": run.digest(dest),
                "questions": questions,
                "supplied_ocr": mode != "noocr",
                "model": "OneJev1.6-0.8B",
                "seconds": elapsed,
                "side": jev.SIDE,
            },
        )


if __name__ == "__main__":
    import onejev

    os.umask(0o077)
    engine = onejev.load(device="hybrid", budget=1024)
    head = Capture(engine.heads["slots"])
    engine.heads["slots"] = head
    for kind in ("noocr", "direct"):
        for count in (192, 1500):
            encode(count, engine, head, kind)
