"""Private 75% precision / 95% recall trial on two frozen samples, 0.8B only."""

import argparse
import os
import re
from collections import Counter
from time import perf_counter

import numpy as np
from scipy.special import logit

from experiments.quality import fastmod as fm

REPORT = fm.REPORT / "targets"
QUESTIONS = list(fm.jev.QUESTIONS)


def cuts(risk, truth, veto):
    """Enumerate possible decisions on inner validation including mandatory holds."""
    pos = truth != "SAFE"
    free = np.flatnonzero(~veto)
    order = free[np.argsort(-risk[free], kind="stable")]
    ends = (
        np.r_[0, np.flatnonzero(np.diff(risk[order])) + 1, len(order)]
        if len(order)
        else np.array([0])
    )
    thresholds = np.r_[np.nextafter(risk.max(), np.inf), risk[order]][ends]

    def tp(cls):
        return (cls & veto).sum() + np.r_[0, np.cumsum(cls[order])][ends]

    hits = tp(pos)
    held = ends + veto.sum()
    fp = held - hits
    precision = hits / np.maximum(held, 1)
    f1 = 2 * hits / np.maximum(held + pos.sum(), 1)

    def first(mask):
        return float(thresholds[np.argmax(mask)])

    def ptarget(n):
        valid = (precision >= n / 100) & (held > 0)
        return (
            first(valid & (hits == hits[valid].max()))
            if valid.any()
            else float(thresholds[0])
        )

    cats = [truth == c for c in ("REJECT", "ADULT")]
    out = {
        "f1_best": first(f1 == f1.max()),
        "p75": ptarget(75),
        "p80": ptarget(80),
        "r95": first(100 * hits >= 95 * pos.sum()),
        "r96": first(100 * hits >= 96 * pos.sum()),
        "both95": first(
            np.logical_and.reduce([100 * tp(c) >= 95 * c.sum() for c in cats])
        ),
        "guard": first(100 * hits >= 97 * pos.sum()),
        "certain": float(thresholds[np.flatnonzero(100 * fp <= 5 * (~pos).sum())[-1]])
        if (100 * fp <= 5 * (~pos).sum()).any()
        else float(thresholds[0]),
    }
    return out


def predict(k, y, a, b):
    if k.ndim == 1:
        return k[b]
    return k[np.ix_(b, a)] @ fm.logistic_dual(k[np.ix_(a, a)], y[a])


def details(rows, mask):
    v = fm.stats(rows, mask)
    misses = [
        r for r, z in zip(rows, mask, strict=True) if not z and r["truth"] != "SAFE"
    ]
    v["missed_topics"] = Counter(r["topic"] for r in misses)
    v["clear_misses"] = sum(not r["borderline"] for r in misses)
    new = np.array([r["source"] == "am_devs" for r in rows])
    v["new"] = fm.stats([r for r, z in zip(rows, new, strict=True) if z], mask[new])
    return v


def triage(truth, masks):
    locked = masks["certain"] & masks["guard"]
    queue = masks["guard"] & ~locked
    low = ~masks["guard"]
    pos = truth != "SAFE"
    need = int(np.ceil(0.95 * pos.sum()))
    return {
        "high": Counter(truth[locked].tolist()),
        "check": Counter(truth[queue].tolist()),
        "low": Counter(truth[low].tolist()),
        "review_count": int(queue.sum()),
        "required_tp_in_review": max(0, need - int((locked & pos).sum())),
        "allowed_fp_in_review_at_minimum_tp": need // 3 - int((locked & ~pos).sum()),
    }


def lexical(raw):
    from sklearn.feature_extraction.text import HashingVectorizer

    texts = [
        re.sub(r"\s+", " ", (r["ocr_raw"] or "").casefold().replace("ё", "е")).strip()
        for r in raw
    ]
    result = 0
    for mode, sizes, scale in [("char_wb", (3, 5), 3), ("word", (1, 2), 1)]:
        vectorizer = HashingVectorizer(
            analyzer=mode, ngram_range=sizes, lowercase=False, n_features=2**20
        )
        x = vectorizer.transform(texts)
        result += scale * (x @ x.T).toarray()
    return result


def kernels(parts, raw, controls):
    parts["meta"][:, 3] = 0  # pHash only groups near copies for cross-validation

    def dot(names):
        x = fm.linear_features(parts, names)
        return x @ x.T

    def block(x):
        return x @ x.T

    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    def probabilities(x):
        return np.column_stack([x, logit(x.clip(0.001, 0.999)) * 0.15])

    scores = parts["scores"][:, :6]
    yield "maximum", scores.max(1)
    yield "six", dot(["scores"])
    yield "fast", dot(["vision", "text"])
    yield "mistral", dot(["mistral", "text"])
    yield "context", dot(["scores", "context"])
    base = dot(["scores", "context", "mistral", "text"])
    yield "combined", base
    grams = lexical(raw)
    yield "words", base + grams
    extra = block(parts["prompts"])
    yield "extended", base + grams + extra
    if controls:
        noocr = parts["noocr"].astype(float)
        direct = parts["direct"].astype(float)
        is_weak = parts["meta"][:, 2].astype(bool)
        # Second read of the same pixels without an external OCR hint only for weak OCR.
        delta = np.where(is_weak[:, None], probabilities(noocr) - parts["scores"], 0.0)
        yield "second_read", base + grams + block(delta)
        yield "direct_max", direct.max(1)
        visual = dot(["mistral", "text"]) + grams
        explicit = block(probabilities(direct)) + 144 * block(
            norm(parts["direct_hidden"])
        )
        yield "direct_context", visual + explicit
        yield "paired", 0.5 * (base + grams + visual + explicit) + extra + block(delta)
        yield (
            "all",
            0.5 * (base + grams + visual + explicit)
            + extra
            + block(probabilities(noocr))
            + 32 * block(norm(parts["noocr_hidden"])),
        )


def evaluate(n, controls, repeat=1):
    include = list(fm.FEATURES)
    if controls:
        include.extend(["noocr", "direct", "direct_hidden", "noocr_hidden"])
    rows, raw, parts, _meta = fm.load(n, include)
    truth = np.array([r["truth"] for r in rows])
    groups = fm.groups(raw)
    veto = parts["meta"][:, 0].astype(bool)
    if any(
        v != bool(set(r["flags"]) - {"vision", "ocr", "similar"})
        for v, r in zip(veto, rows, strict=True)
    ):
        raise ValueError("Unexpected rule")
    if any(
        r["ocr_status"] not in ("ok", "no_text") or r["vision_status"] != "ok"
        for r in raw
    ):
        raise ValueError("Technical failure requires review")
    name = "full" if controls else "base"
    result = {
        "n": n,
        "seed": fm.SEED,
        "groups": len(set(groups)),
        "thematic": details(rows, veto),
        "models": {},
    }
    private = {"sha256": np.asarray([r["sha256"] for r in rows])}
    for model, k in kernels(parts, raw, controls):
        trials = []
        start = perf_counter()
        for iteration in range(repeat):
            risk, masks, limits, folds = fm.crossfit(
                k,
                truth,
                groups,
                veto,
                fm.SEED + 101 * iteration,
                predict,
                calibrate=cuts,
            )
            if iteration == 0:
                private["folds"] = folds
                private[model] = risk
                for mode, mask in masks.items():
                    private[model + "_" + mode] = mask
                v = {
                    "metrics": {mode: details(rows, z) for mode, z in masks.items()},
                    "limits": limits,
                    "triage": triage(truth, masks),
                }
                # Optimistic diagnostic on the same OOF ranks, never used for reported estimates.
                bounds = cuts(risk, truth, veto)
                v["retrospective"] = {
                    key: fm.stats(rows, veto | (risk >= bounds[key]))
                    for key in ["p75", "r95"]
                }
            trials.append({mode: fm.stats(rows, z) for mode, z in masks.items()})
        v["trials"] = trials
        v["cv_s"] = perf_counter() - start
        result["models"][model] = v
        print(
            n,
            model,
            *(
                f"{mode}={m['precision'] or 0:.3f}/{m['restricted']['recall']:.3f}"
                for mode, m in v["metrics"].items()
                if mode not in ("guard", "certain")
            ),
            flush=True,
        )
    file = fm.WORK / f"target-{name}-{n}.npz"
    np.savez(file, **private)
    result["sha256"] = fm.run.digest(file)
    fm.run.save(REPORT / f"{name}-{n}.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    REPORT.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, choices=(192, 1500))
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    evaluate(args.n, args.controls, args.repeat)
