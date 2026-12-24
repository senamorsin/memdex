"""Aggregate-only Decision comparison on the original 192 images."""

import json
import os
from pathlib import Path

from experiments.quality import strict_decision as run
from experiments.quality import strict_decision_eval as score
from experiments.quality import strict_decision_fusion as fusion


def crosscheck(rows, cascade):
    split = score.fold_ids(rows)
    hold = {}
    thresholds = []
    for fold in range(5):
        train = [r for r in rows if split[r["sha256"]] != fold]
        test = [r for r in rows if split[r["sha256"]] == fold]
        options = []
        for small in score.FIRST if cascade else (None,):
            if not any(
                r["truth"] != "SAFE" and not score.first_blocked(r, small)
                for r in train
            ):
                continue
            cut = score.fit(train, small)
            kept = len(train) - sum(score.decisions(train, small, cut))
            options.append((kept, small, cut))
        _, small, cut = max(options, key=lambda x: x[0])
        thresholds.append({"small": small, "threshold": cut})
        for row, blocked in zip(test, score.decisions(test, small, cut), strict=True):
            hold[row["sha256"]] = blocked
    result = score.pilot.evaluate(rows, [hold[r["sha256"]] for r in rows])
    return dict(result, folds=thresholds)


def add_crosschecks(rows, result):
    result["single"]["cv"] = crosscheck(rows, False)
    if result["cascade"]:
        result["cascade"]["cv"] = crosscheck(rows, True)


def baseline(rows):
    for r in rows:
        r.update(risk=r["small"], seconds=r["seconds_small"])
    single = score.measure(rows, None, score.fit(rows, None))
    result = {
        "single": single,
        "cascade": None,
        "seconds": sum(r["seconds"] for r in rows),
        **score.diagnostics(rows),
    }
    add_crosschecks(rows, result)
    return result


def build():
    rows = score.load_rows(192)
    models = {"0.8b": baseline(rows)}
    for model in run.MODELS:
        selection = json.loads((run.REPORT / f"{model}-selection.json").read_bytes())
        cfg = score.attach(rows, model)
        computed = score.select(rows)
        if (
            selection["scores_sha256"] != cfg["scores_sha256"]
            or selection["reference"] != score.pilot.REFERENCE
            or selection["rules"] != score.PILOT_RULES
            or selection["policies"] != computed["policies"]
        ):
            raise ValueError("Incompatible pilot results")
        add_crosschecks(rows, computed)
        models[model] = dict(computed, seconds=cfg["seconds"])
    merged = fusion.build(list(models))
    topics = json.loads((run.REPORT / "topics-192.json").read_bytes())
    if (
        topics["hashes"] != merged["scores_sha256"]
        or topics["reference"] != merged["reference"]
        or topics["rules"] != merged["rules"]
        or topics["models"].keys() != models.keys()
    ):
        raise ValueError("Topic results must use the same pilot and predictions")
    return {
        "population": score.POPULATION,
        "pilot": models,
        "fusion": merged,
        "topics": topics,
    }


def render(stats):
    template = Path(__file__).with_name("strict_decision_report.html").read_text()
    payload = json.dumps(stats, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__STATS__", payload)


if __name__ == "__main__":
    os.umask(0o077)
    data = build()
    run.save(run.REPORT / "comparison-192.json", data)
    (run.REPORT / "report-192.html").write_text(render(data))
