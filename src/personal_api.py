"""Private ranking requests. Search results stay within one public catalogue."""

import json
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src import accounts
from src.normalize import normalize
from src.personalization import Personalizer, exact_search

MemeID = Annotated[str, Field(min_length=1, max_length=128)]
Stamp = Annotated[float, Field(ge=0, le=253402300799)]


class Options(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["personal", "discover", "feed"]
    q: str = Field(default="", max_length=512)
    mode: Literal[
        "auto",
        "base",
        "candidates",
        "bm25",
        "ocr",
        "desc",
        "rrf",
        "rerank",
        "vision",
        "mistral",
        "quality",
    ] = "auto"
    k: int = Field(default=100, ge=1, le=100)
    grid: bool = False
    origin: Literal["typed", "example", "switch", "navigation", "retry", "api"] = "api"
    emotion: str | None = Field(default=None, min_length=1, max_length=128)
    saved: list[MemeID] = Field(default_factory=list, max_length=50000)
    times: dict[MemeID, Stamp] = Field(default_factory=dict, max_length=50000)
    weight: float = Field(default=0.1, ge=0, le=0.1)
    categories: bool = False
    diversity: float = Field(default=0.8, ge=0, le=1)
    centers: int = Field(default=1, ge=1, le=5)
    baseline: bool = False


async def parse(request):
    accounts.check_write(request)
    # Keep raw favorites out of URLs, access logs and validation error bodies.
    body = await accounts._body(request, 16 * 1024**2)
    try:
        options = Options.model_validate(body)
    except ValidationError:
        raise HTTPException(
            422, "Проверьте параметры персонализации.", headers=accounts.PRIVATE
        ) from None
    if options.kind != "feed" and not normalize(options.q):
        raise HTTPException(422, "Введите запрос", headers=accounts.PRIVATE)
    return options


def index(engine):
    related = getattr(engine, "related", None)
    if related is None:
        return None
    catalogue = engine.catalogue
    return Personalizer(*related, catalogue.items, catalogue.aliases)


def rank(request, options, compare, arrived, rank_query):
    engine = request.app.state.search
    model = getattr(engine, "personalizer", None)
    uid = accounts.current_user(request)
    accounts._check_tab(request, uid)
    kind, limit = options.kind, options.k
    meta = {"kind": kind, "used": 0, "applied": False}

    def search(k):
        return rank_query(engine, options.q, options.mode, k, options.emotion, arrived)

    if kind != "feed" and exact_search(options.q, options.mode):
        control, fallback = search(limit)
        return control, control, fallback, meta

    if uid is None:
        saved, times = options.saved, options.times
    else:
        # Never combine account and guest histories or trust client-side account IDs.
        times = accounts.favorite_history(request, uid)
        saved = list(times)

    if model is None:
        if kind == "feed":
            return [], [], False, meta
        control, fallback = search(limit if kind == "personal" else 100)
        if kind == "discover":
            excluded = set(engine.catalogue.unique(saved))
            control = [i for i in control if i not in excluded][:limit]
        return control, control, fallback, meta

    profile = model.profile(saved, times)
    meta["used"] = profile.used
    if kind == "feed":
        allowed = engine._eligible(options.emotion) if options.emotion else None
        control = []
        if compare or options.baseline:
            control = model.feed(
                model.profile(saved, baseline=True),
                k=limit,
                allowed=allowed,
                diversity=1,
            )
        if options.baseline and not compare:
            return control, control, False, meta
        ids = model.feed(
            profile,
            k=limit,
            allowed=allowed,
            diversity=options.diversity,
            centers=options.centers,
        )
        meta["applied"] = bool(ids)
        return control, ids, False, meta

    if kind == "personal" and (profile.vector is None or options.weight == 0):
        control, fallback = search(limit)
        return control, control, fallback, meta

    # Both sides of a comparison use a single frozen retrieval, including fallbacks.
    control, fallback = search(100)
    if kind == "discover":
        control = [key for key in control if key not in profile.excluded]
        ids = model.discover(control, profile, diversity=options.diversity)
    else:
        hybrid = getattr(engine, "hybrid", None)
        pinned = options.mode == "auto" and hybrid and hybrid.spec["keep_first"]
        ids = model.personal(
            control,
            profile,
            weight=options.weight,
            categories=options.categories,
            keep_first=bool(pinned),
        )
    meta["applied"] = True
    return control[:limit], ids[:limit], fallback, meta


def cards(engine, ids, mode, grid):
    cache = getattr(engine, "grid" if grid else "cards", None)
    if cache is None or mode == "quality":
        return [engine.details(i, mode) for i in ids]
    return [json.loads(cache[i]) for i in ids if i in engine.catalogue.items]
