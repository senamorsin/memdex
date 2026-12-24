"""Generate an offline comparison from aggregate metrics. No examples in HTML."""

import json
import os
from pathlib import Path

import numpy as np

from experiments.quality import fastmod as fm

NAMES = {
    "specific": "14 вопросов",
    "specific_visual": "14 вопросов + Mistral + E5",
    "specific_scores": "14 + 6 вопросов",
    "rules_scores": "6 вопросов",
    "fast": "Зрение OneJev + E5",
    "fast_scores": "Зрение OneJev + E5 + 6 вопросов",
    "context": "Контекст OneJev",
    "context_text": "Контекст OneJev + E5",
    "mistral_text": "Mistral + E5",
    "mistral_scores": "Mistral + E5 + 6 вопросов",
    "combined": "Контекст OneJev + Mistral + E5",
    "fast_ru": "Зрение OneJev + E5 + RuBERT",
    "context_ru": "Контекст OneJev + E5 + RuBERT",
    "linear_fast": "Зрение OneJev + E5",
    "linear_context": "Контекст OneJev",
    "linear_mistral": "Mistral + E5",
    "linear_combined": "Контекст OneJev + Mistral + E5",
    "linear_prompts": "14 вопросов + Mistral + E5",
}
MODES = (
    "r97",
    "r98",
    "r99",
    "joint97",
    "joint98",
    "f1_rules",
    "f1",
    "soft_r97",
    "soft_r98",
    "soft_f1_rules",
)


def pack(v):
    return [v["good_retained"], v["reject"]["missed"], v["adult"]["missed"]]


def queue(scores, folds, safe):
    # Rank items within the same test fold only. No labels enter this ordering.
    groups = [np.flatnonzero(folds == i) for i in range(5)]
    order = [ix[np.argsort(scores[ix], kind="stable")] for ix in groups]
    result = []
    for p in range(0, 101, 5):
        ix = np.concatenate([ids[: round(len(ids) * p / 100)] for ids in order])
        result.append([len(ix), int(safe[ix].sum())])
    return result


def data(n):
    bench = json.loads((fm.REPORT / f"benchmark-{n}.json").read_bytes())
    stability = json.loads((fm.REPORT / f"stability-{n}.json").read_bytes())
    legacy = Path("results/decision")
    if n == 192:
        v = json.loads((legacy / "topics-192.json").read_bytes())["models"]["0.8b"][
            "margins"
        ]["0.05"]["cv"]
        baselines = [bench["baseline"], v]
    else:
        policies = json.loads((legacy / "onejev-1500/comparison.json").read_bytes())[
            "policies"
        ]
        baselines = [policies["previous"], policies["0.05"]]
    result = {
        "models": {},
        "base": [],
        "counts": {},
        "fixed": bench["fixed_seconds"],
        "seconds": bench["features"]["scores"]["seconds"],
    }
    path = fm.WORK / f"oof-{n}.npz"
    if fm.run.digest(path) != bench["oof_sha256"]:
        raise ValueError("Invalid prediction cache")
    rows = fm.prior.load_rows(n)
    safe = np.asarray([r["truth"] == "SAFE" for r in rows])
    with np.load(path, allow_pickle=False) as z:
        if list(z["sha256"]) != [r["sha256"] for r in rows]:
            raise ValueError("Invalid sample order")
        for key, model in bench["models"].items():
            trials = stability["models"].get(key, {}).get("trials", [])
            cache = bench["features"]["mistral"]
            saved = (
                cache["seconds"] - cache["encode_seconds"]
                if "mistral" in model["recipe"]
                else 0
            )
            result["models"][key] = {
                "cached": model["feature_s"] - saved,
                "label": NAMES[key],
                "time": model["feature_s"],
                "curve": queue(z[key], z["folds"], safe),
                "repeats": {
                    mode: [pack(t[mode]) for t in trials]
                    for mode in MODES
                    if trials and mode in trials[0]
                },
                "modes": {},
            }
            for mode in MODES:
                v = model["modes"][mode]
                result["models"][key]["modes"][mode] = [
                    pack(v),
                    pack(v["am_devs"]),
                    pack(v["old"]),
                ]
    for v in baselines:
        result["base"].append(
            [pack(v)] + ([pack(v["am_devs"]), pack(v["old"])] if n == 1500 else [])
        )
    v = bench["models"]["linear_fast"]["modes"]["r98"]
    result["counts"] = [
        [r["good"], r["reject"]["positives"], r["adult"]["positives"]]
        for r in (v, v["am_devs"], v["old"])
    ]
    return result


def render():
    os.umask(0o077)
    payload = json.dumps(
        {n: data(n) for n in (192, 1500)},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    template = Path(__file__).with_suffix(".html").read_text()
    (fm.REPORT / "report.html").write_text(
        template.replace("__RESULTS__", payload.replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    render()
