"""Lossless originals live in ocr_raw; this module is used only for indexing."""

import unicodedata
from functools import lru_cache

import regex as re

WORD = re.compile(r"[\p{L}\p{M}\p{N}_]+|\X")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").lower().replace("ё", "е").split())


@lru_cache(maxsize=1)
def morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=200000)
def lemma(token):
    if re.fullmatch("[а-я]+", token) and morph().word_is_known(token):
        return morph().parse(token)[0].normal_form
    return token


def tokenize(text, mode="norm"):
    tokens = [
        w
        for w in WORD.findall((text or "") if mode == "raw" else normalize(text))
        if not w.isspace()
    ]
    return list(map(lemma, tokens)) if mode == "lemma" else tokens
