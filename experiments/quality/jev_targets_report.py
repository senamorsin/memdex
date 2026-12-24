"""Portable, aggregate-only dashboard for the 75/95 experiment."""

import json
import os
from pathlib import Path

import numpy as np

from experiments.quality import fastmod as fm
from experiments.quality.jev_targets import REPORT

LABELS = {
    "maximum": "OneJev · максимум из 6",
    "six": "OneJev · 6 оценок + признаки",
    "fast": "Зрение OneJev + E5",
    "mistral": "Mistral + E5",
    "context": "Контекст OneJev",
    "combined": "Контекст + Mistral + E5",
    "words": "Комбинация + фрагменты OCR",
    "extended": "Фрагменты OCR + 14 вопросов¹",
    "second_read": "Повтор при слабом OCR¹",
    "direct_max": "Уточнённые вопросы · максимум",
    "direct_context": "Уточнённые вопросы + векторы",
    "paired": "Оба набора вопросов + повтор¹",
    "all": "Все признаки + повтор на всех¹",
}


def count(v):
    return [v["good_hidden"], v["reject"]["missed"], v["adult"]["missed"]]


def load(n):
    study = json.loads((REPORT / f"full-{n}.json").read_bytes())
    checks = json.loads((REPORT / f"attribution-{n}.json").read_bytes())
    totals = study["thematic"]
    rows, _, parts, _ = fm.load(n, [])
    safe = np.array([r["truth"] == "SAFE" for r in rows])
    veto = parts["meta"][:, 0] > 0
    risk = parts["scores"][:, :6].max(axis=1)
    sweep = []
    for level in range(101):
        held = veto | (risk >= level / 100)
        sweep.append([int((held & ~safe).sum()), int((held & safe).sum())])
    data = {
        "sweep": sweep,
        "models": {},
        "checks": {},
        "totals": [
            [t["good"], t["reject"]["positives"], t["adult"]["positives"]]
            for t in (totals, totals["new"])
        ],
    }
    for model, d in study["models"].items():
        data["models"][model] = {
            "name": LABELS[model],
            "modes": {
                key: [count(v), count(v["new"]), [count(t[key]) for t in d["trials"]]]
                for key, v in d["metrics"].items()
            },
        }
    for label, profile in checks["profiles"].items():
        data["checks"][label] = {
            "cuts": [profile["thresholds"][key] for key in fm.jev.QUESTIONS],
            "variants": {},
        }
        for key, v in profile["variants"].items():
            data["checks"][label]["variants"][key] = {
                "model": count(v["model"]),
                "veto": count(v["thematic"]),
                "legacy": count(v["all_rules"]),
                "hits": list(v["all_good"]["at_least_one"].values()),
                "single": list(v["all_good"]["only_one"].values()),
                "median": list(v["median_safe"].values()),
                "below": v["all_good"]["below_half"],
                "two": v["all_good"]["politics_extremism_only"],
                "changes": v["change"]["safe"],
            }
    return data


if __name__ == "__main__":
    os.umask(0o077)
    payload = json.dumps(
        {n: load(n) for n in (192, 1500)},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    html = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("__DATA__", payload.replace("<", "\\u003c"))
    )
    (REPORT / "report.html").write_text(html)
