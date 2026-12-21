"""Generate label-independent directions for offline zero-shot comparisons on CPU."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from src.embeddings import Encoder

# No study items or votes are used here. Both languages help with CLIP pretraining.
PAIRS = [
    ("очень смешной мем", "скучный несмешной мем"),
    ("an absolutely hilarious internet meme", "a boring unfunny internet meme"),
    ("свежая остроумная шутка", "старая банальная шутка"),
    ("clever unexpected punchline", "predictable cliché"),
    ("абсурдный и нелепый юмор", "серьёзное утверждение"),
    ("жизненная ситуация, в которой узнаёшь себя", "непонятная ситуация"),
    ("сарказм и самоирония", "поучительная цитата"),
    ("фотография со смешной подписью", "открытка с пожеланием"),
    ("смешная переписка", "обычный разговор"),
    ("мем, который хочется отправить друзьям", "скучная картинка с текстом"),
]
FILE = Path("results/quality_v3/directions.npz")


def signature():
    return hashlib.sha256(json.dumps(PAIRS).encode()).hexdigest()


def generate():
    import torch

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        raise ValueError("Run with CUDA_VISIBLE_DEVICES='' to leave search running")
    prompts = [text for pair in PAIRS for text in pair]
    mats = {}
    for model in ("mistral", "bgecpu"):
        vec = Encoder(model).encode(prompts, batch=8)
        directions = vec[::2] - vec[1::2]
        mats[model] = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = FILE.with_suffix(".tmp.npz")
    np.savez(temp, signature=signature(), **mats)
    temp.replace(FILE)


def similarities(views):
    with np.load(FILE, allow_pickle=False) as data:
        if data["signature"] != signature():
            raise ValueError("Refresh the prompt vectors")
        return {
            "visual": views["mistral_image"] @ data["mistral"].T,
            "meaning": views["bge_meaning"] @ data["bgecpu"].T,
            "ocr": views["bge_ocr"] @ data["bgecpu"].T,
        }


if __name__ == "__main__":
    os.umask(0o077)
    generate()
