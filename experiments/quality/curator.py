"""Aggregate screening decisions for the loopback-only study report."""

from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from experiments.quality.context import BASE, ROOT, digest
from experiments.quality_rating import WEB
from src.clearance import screened
from src.content_filter import CATEGORIES, CORE

router = APIRouter()
ADULT = {*CORE, "age_marker", "previous_adult"}
REVIEW = {
    *CATEGORIES,
    "age_marker",
    "previous_hold",
    "visual",
    "visual_missing",
    "visual_judge_error",
    "ocr_error",
    "ocr_uncertain",
    "description_error",
}


def summary():
    path = ROOT / "catalogue/screened.parquet"
    stamp = digest(path)
    allowed = screened(path, BASE / "indexed.parquet")
    table = pq.read_table(
        path, columns=["visible", "adult", "adult_evidence", "review"]
    )
    if digest(path) != stamp:
        raise ValueError("Screening changed during verification")

    groups = Counter()
    reasons = Counter()
    review = 0
    for row in table.to_pylist():
        # Only known labels can contribute a key. Never echo arbitrary evidence.
        marks = set(row["adult_evidence"] or ())
        holds = set(row["review"] or ())
        if row["visible"] is True:
            if row["adult"] is not None or marks or holds:
                raise ValueError("Contradictory clearance")
            continue
        if row["visible"] is not False:
            raise ValueError("Missing clearance")
        if row["adult"] is True and marks and marks <= ADULT and not holds:
            group = [key for key in CORE if key in marks]
            if marks & {"age_marker", "previous_adult"}:
                group.append("marker")
            groups["+".join(group)] += 1
        elif row["adult"] is None and not marks and holds and holds <= REVIEW:
            review += 1
            # Multiple reasons can apply, each at most once per card.
            reasons.update(holds)
        else:
            raise ValueError("Invalid screening decision")

    return {
        "total": table.num_rows,
        "visible": len(allowed),
        "adult": groups.total(),
        "review": review,
        "adult_groups": dict(groups.most_common()),
        "review_reasons": dict(reasons.most_common()),
    }


@router.get("/curator")
def page():
    return FileResponse(WEB / "quality/curator.html")


@router.get("/api/curator")
def overview():
    try:
        return summary()
    except (OSError, ValueError, TypeError, pa.ArrowException):
        raise HTTPException(503, "Сводка проверки пока недоступна") from None
