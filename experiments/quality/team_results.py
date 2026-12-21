"""Read-only local progress and aggregate metrics for the five questionnaires."""

import sqlite3
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, NonNegativeInt

from experiments.quality.completion import snapshot
from experiments.quality.context import digest, read
from experiments.quality_rating import WEB

router = APIRouter()
SUMMARY = Path("results/quality_team/summary.json")
COMPARISON = Path("results/quality_v3/comparison.json")
Score = Annotated[float, Field(ge=0, le=1)]
Difference = Annotated[float, Field(ge=-1, le=1)]
Rate = Score | None


# Explicit schemas also discard private fields if the experiment adds more data.
class Cleaning(BaseModel):
    source: NonNegativeInt
    unique: NonNegativeInt
    copies: NonNegativeInt
    groups: NonNegativeInt
    cleaned_captions: NonNegativeInt
    visible: NonNegativeInt


class Metrics(BaseModel):
    auc: Rate
    ap: Rate
    balanced_accuracy: Rate
    accuracy: Rate


class Models(BaseModel):
    constant: Metrics | None = None
    v2: Metrics | None = None
    mistral: Metrics | None = None
    ocr_raw: Metrics | None = None
    ocr_clean: Metrics | None = None
    combined_raw: Metrics | None = None
    combined: Metrics | None = None
    svm: Metrics | None = None


class Evaluation(BaseModel):
    votes: NonNegativeInt
    n: NonNegativeInt
    groups: NonNegativeInt
    changed_ocr: NonNegativeInt | None = None
    conflicts: NonNegativeInt
    rate: Rate
    folds: NonNegativeInt
    models: Models


class VisionScores(BaseModel):
    v2: Score
    five: Score
    strict: Score
    zero: Score
    mixed: Score


class VisionComparison(BaseModel):
    memes: NonNegativeInt
    votes: NonNegativeInt
    auc: VisionScores
    delta_ci95: list[Difference] = Field(min_length=2, max_length=2)


class RankingSplit(BaseModel):
    memes: NonNegativeInt
    v2: Score
    blend: Score


class Ranking(BaseModel):
    methods: NonNegativeInt
    development: RankingSplit
    holdout: RankingSplit


class Comparison(BaseModel):
    vlm: VisionComparison
    ranking: Ranking


class Pair(BaseModel):
    pair: list[int]
    agreement: Score


class Panel(BaseModel):
    excluded: list[int]
    match: Score
    fleiss: Difference
    v2: Score
    train: Score
    delta_ci95: list[Difference] = Field(min_length=2, max_length=2)


class Agreement(BaseModel):
    memes: NonNegativeInt
    three_two: NonNegativeInt
    four_one: NonNegativeInt
    unanimous: NonNegativeInt
    pairs: list[Pair]
    models: list[Panel]


class WeightedScores(BaseModel):
    equal: Score
    agreement: Score
    kappa: Score


class Weighting(BaseModel):
    repeats: NonNegativeInt
    changed: NonNegativeInt
    flipped: NonNegativeInt
    image: WeightedScores
    ridge_joint: WeightedScores
    prior_joint: WeightedScores


def weighting(summary):
    try:
        stats = read(COMPARISON.with_name("weights.json"))
        if (
            stats["source"] != digest(SUMMARY.with_name("completed.json"))
            or stats["groups"] != summary["evaluation"]["groups"]
            or stats["votes"] != summary["evaluation"]["n"]
        ):
            return None
        scores = {
            model: {
                key: stats["models"][model][key]["mean_auc"]
                for key in ("equal", "agreement", "kappa")
            }
            for model in ("image", "ridge_joint", "prior_joint")
        }
        return Weighting.model_validate({**stats, **scores}, strict=True)
    except (OSError, KeyError, ValueError, TypeError):
        return None


def agreement(summary):
    """Only anonymous pairs and group metrics may leave the offline experiment."""
    try:
        source = digest(SUMMARY.with_name("completed.json"))
        match = read(COMPARISON.with_name("agreement.json"))
        training = read(COMPARISON.with_name("ablation.json"))
        if not (
            training["source"] == match["source"] == source
            and training["memes"] == summary["evaluation"]["groups"]
            and training["votes"] == summary["evaluation"]["n"]
        ):
            return None
        scores = training["models"]["prior_joint"]["training_exclusions"]
        panels = []
        expected = [list(d) for n in range(3) for d in combinations(range(1, 6), n)]
        for row in [match["all"], *match["omit"]]:
            drop = row.get("excluded", [])
            result = scores[",".join(map(str, drop)) or "none"]
            panels.append(
                {
                    "excluded": drop,
                    "match": row["agreement"]["estimate"],
                    "fleiss": row["fleiss"]["estimate"],
                    "v2": row["auc"]["estimate"],
                    "train": result["auc"],
                    "delta_ci95": result["ci95"],
                }
            )
        pairs = [
            {"pair": r["pair"], "agreement": r["agreement"]["estimate"]}
            for r in match["pairs"]
        ]
        panel = Agreement.model_validate(
            {**match, "pairs": pairs, "models": panels}, strict=True
        )
        if (
            [r.excluded for r in panel.models] == expected
            and [r.pair for r in panel.pairs] == expected[6:]
            and panel.three_two + panel.four_one + panel.unanimous == panel.memes
            and all(r.delta_ci95[0] <= r.delta_ci95[1] for r in panel.models)
        ):
            return panel
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


def comparison(summary):
    """Keep the original report available while the optional experiment runs."""
    try:
        data = read(COMPARISON)
        if any(data[k] != summary[k] for k in ("fingerprint", "completed_at")):
            return None
        scores = Comparison.model_validate(data, strict=True)
        lo, hi = scores.vlm.delta_ci95
        groups = summary["evaluation"]["groups"]
        if (
            lo <= hi
            and scores.vlm.memes + 10 == groups
            and scores.ranking.development.memes + scores.ranking.holdout.memes
            == groups
        ):
            return scores
    except (OSError, KeyError, ValueError, TypeError):
        return None


@router.get("/team-results")
def page():
    return FileResponse(WEB / "quality/team-results.html")


@router.get("/api/team-results")
def report():
    try:
        state = snapshot()
        progress = state["progress"]
        if len(progress) != 5 or any(
            type(n) is not int or not 0 <= n <= 200 for n in progress
        ):
            raise ValueError("Invalid progress")
        result = {"progress": progress}
        if not state["complete"] or progress != [200] * 5 or not SUMMARY.is_file():
            return result
        data = read(SUMMARY)
        if data["fingerprint"] != state["fingerprint"]:
            return result
        comparison_scores = comparison(data)
        panel = agreement(data)
        weighted = weighting(data)
        return {
            **result,
            **({"comparison": comparison_scores} if comparison_scores else {}),
            **({"agreement": panel} if panel else {}),
            **({"weighting": weighted} if weighted else {}),
            "completed_at": datetime.fromisoformat(data["completed_at"]),
            "cleaning": Cleaning.model_validate(data["cleaning"], strict=True),
            "evaluation": Evaluation.model_validate(
                data["evaluation"], strict=True
            ).model_dump(exclude_unset=True),
        }
    except (OSError, sqlite3.Error, KeyError, ValueError, TypeError):
        raise HTTPException(503, "Сводка команды пока недоступна") from None
