"""Embed the hand-written names of reactions and subjects on the local CPU."""

import hashlib
import json
import os

import numpy as np

from experiments.quality.meme_clusters import OUT
from experiments.quality.meme_vocab import EMOTIONS, TOPICS
from src.normalize import normalize

BACKGROUND = {
    "other": "мем с текстом|an internet meme with text|a funny meme",
    "text": "надпись текст на белом фоне|a screenshot with text",
    "people": "человек портрет лицо с нейтральным выражением|a neutral facial expression",
    "scene": "предметы на фотографии|a photograph of a scene or objects",
}


def vocabulary():
    return [
        s.split("|")
        for s in (*TOPICS.values(), *EMOTIONS.values(), *BACKGROUND.values())
    ]


def path():
    stamp = hashlib.sha256(json.dumps(vocabulary()).encode()).hexdigest()[:20]
    return OUT / f"anchors-{stamp}.npy"


def embed():
    from experiments.quality.meme_clusters import unit
    from src.mistral_query import MistralQueryEncoder

    groups = vocabulary()
    model = MistralQueryEncoder("cpu")
    values = model.encode([normalize(t) for g in groups for t in g], batch=8)
    means = [
        part.mean(axis=0)
        for part in np.split(values, np.cumsum([len(g) for g in groups])[:-1])
    ]
    OUT.mkdir(exist_ok=True, parents=True)
    np.save(path(), unit(np.stack(means)), allow_pickle=False)
    print("Encoded", len(means), "concepts")


if __name__ == "__main__":
    os.umask(0o077)
    embed()
