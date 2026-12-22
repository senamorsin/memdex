"""Private, single-participant annotation server. No prediction is sent before commitment."""

import hashlib
import json
import random
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from experiments.quality import study_ballot
from experiments.quality.generation_alignment import validate
from experiments.quality.generation_eval import write
from experiments.quality.generation_study import ROOT, ROUND, TOPICS
from experiments.quality.study_models import (
    MODELS,
    TASKS,
    body_for,
    path_for,
    ready,
    rows,
    signature,
)

UI = Path("web/alignment")


def metrics(pairs):
    """Rows are the participant's votes, columns are predictions."""
    matrix = [[0] * 3 for _ in range(3)]
    for human, model in pairs:
        matrix[human][model] += 1
    n = len(pairs)
    exact = sum(matrix[i][i] for i in range(3))
    near = sum(abs(h - m) == 1 for h, m in pairs)
    opposite = n - exact - near
    distance = near + 2 * opposite
    human_counts = list(map(sum, matrix))
    model_counts = list(map(sum, zip(*matrix)))
    expected = sum(h * m for h, m in zip(human_counts, model_counts))
    expected_distance = sum(
        abs(i - j) * h * m
        for i, h in enumerate(human_counts)
        for j, m in enumerate(model_counts)
    )
    return {
        "total": n,
        "exact": exact,
        "near": near,
        "opposite": opposite,
        "weighted": (exact + 0.5 * near) / n,
        "mae": distance / n,
        "weighted_kappa": None
        if not expected_distance
        else 1 - n * distance / expected_distance,
        "kappa": None
        if expected == n * n
        else (n * exact - expected) / (n * n - expected),
        "matrix": matrix,
    }


def key(row, task):
    fields = [row["index"], task, row["topic"], row["prompt"], row["caption"]]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:24]


def card(row, task, votes):
    token = key(row, task)
    item = {"id": token, "task": task, "score": votes.get(token)}
    if task != "flux":
        item["topic"] = row["topic"]
    if task != "final":
        item["prompt"] = row["prompt"]
    if task == "idea":
        item["caption"] = row["caption"]
    else:
        item["image"] = "/image/" + token
    return item


class Vote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[a-f0-9]{24}$")
    score: int = Field(ge=0, le=2)


class Study:
    def __init__(self, root, assistant=False, round_number=None):
        self.assistant = assistant
        self.round_number = round_number or (2 if assistant else 1)
        self.root = root
        self.lock = RLock()
        self.path = root / "participant.json"
        self.comparisons = {}
        self.record = (
            json.loads(self.path.read_text())
            if self.path.is_file()
            else {"votes": {}, "finished": False}
        )

    def save(self, data):
        tmp = self.path.with_suffix(".tmp")
        write(tmp, data)
        tmp.chmod(0o600)
        tmp.replace(self.path)
        self.record = data

    def cards(self, records):
        items = []
        for n, task in enumerate(TASKS):
            group = [
                card(r, task, self.record["votes"]) for r in records if ready(r, task)
            ]
            # Keep the presentation order fixed as the generation worker fills a block.
            order = list(range(1, len(TOPICS) + 1))
            random.Random(871 + n).shuffle(order)
            rank = {key(r, task): order.index(r["index"]) for r in records}
            items.extend(sorted(group, key=lambda item: rank[item["id"]]))
            if len(group) < len(TOPICS):
                break
        return items

    def compare(self, records, assistant=False):
        if assistant in self.comparisons:
            return self.comparisons[assistant]
        paths = study_ballot.path_for if assistant else path_for
        names = {t: study_ballot.MODEL for t in TASKS} if assistant else MODELS
        results = []
        for row in records:
            i = row["index"]
            entry = {k: row[k] for k in ("topic", "prompt", "caption")}
            entry.update(
                image="/image/" + key(row, "final"),
                background="/image/" + key(row, "flux"),
            )
            for task in TASKS:
                stored = json.loads(paths(self.root, i, task).read_text())
                expected = (
                    study_ballot.digest(study_ballot.stimulus(self.root, row, task))
                    if assistant
                    else signature(body_for(self.root, row, task))
                )
                if stored["model"] != names[task] or stored["input"] != expected:
                    raise HTTPException(
                        409, "Набор для автоматической оценки изменился."
                    )
                result = validate(stored["result"])
                entry[task] = {
                    "human": self.record["votes"][key(row, task)],
                    "model": result["score"],
                    "evidence": result["evidence"],
                }
            results.append(entry)
        summary = {"rows": results}
        all_pairs = []
        for task in TASKS:
            pairs = [(r[task]["human"], r[task]["model"]) for r in results]
            summary[task] = {"model": names[task], **metrics(pairs)}
            all_pairs.extend(pairs)
        summary["overall"] = metrics(all_pairs)
        self.comparisons[assistant] = summary
        return summary

    def state(self):
        with self.lock:
            records = rows(self.root)
            count = len(TOPICS)
            finished = self.record["finished"]
            paths = study_ballot.path_for if self.assistant else path_for
            judged = sum(
                paths(self.root, r["index"], t).is_file()
                for r in records
                for t in TASKS
            )
            data = {
                "round": self.round_number,
                "total": count,
                "ready": sum(ready(r, "flux") for r in records),
                "judged": judged,
                "finished": finished,
                "items": [] if finished else self.cards(records),
                "comparison": None,
            }
            if finished and judged == len(TASKS) * count and data["ready"] == count:
                data["comparison"] = self.compare(records, self.assistant)
                if self.assistant and all(
                    path_for(self.root, r["index"], t).is_file()
                    for r in records
                    for t in TASKS
                ):
                    data["comparison"] = {
                        **data["comparison"],
                        "qwen": self.compare(records),
                    }
            return data


def create_app(root=ROOT, assistant=False, round_number=None):
    study = Study(root, assistant=assistant, round_number=round_number)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    @app.middleware("http")
    async def private(request: Request, call_next):
        origin = str(request.base_url).rstrip("/")
        mime = request.headers.get("content-type", "").split(";")[0]
        if request.method == "POST" and (
            mime != "application/json"
            or request.headers.get("origin", origin) != origin
        ):
            return JSONResponse({"detail": "Обновите страницу."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/")
    def page():
        return FileResponse(UI / "index.html")

    @app.get("/study.js")
    def js():
        return FileResponse(UI / "study.js")

    @app.get("/study.css")
    def css():
        return FileResponse(UI / "study.css")

    @app.get("/ui/{name}")
    def font(name: str):
        if name not in (
            "inter-cyrillic-wght-normal.woff2",
            "inter-latin-wght-normal.woff2",
        ):
            raise HTTPException(404)
        return FileResponse(Path("web/ui") / name)

    @app.get("/api/state")
    def state():
        return study.state()

    @app.get("/image/{token}")
    def image(token: str):
        for row in rows(root):
            for task, suffix in (("final", ""), ("flux", "-bg")):
                if ready(row, task) and key(row, task) == token:
                    return FileResponse(
                        root / f"{row['index']:02}{suffix}.png", media_type="image/png"
                    )
        raise HTTPException(404)

    @app.post("/api/vote")
    def vote(body: Vote):
        with study.lock:
            if study.record["finished"]:
                raise HTTPException(409, "Оценки уже зафиксированы.")
            if body.id not in {item["id"] for item in study.cards(rows(root))}:
                raise HTTPException(404, "Задание недоступно.")
            votes = {**study.record["votes"], body.id: body.score}
            study.save({"votes": votes, "finished": False})
            return {"ok": True}

    @app.post("/api/finish")
    def finish():
        with study.lock:
            items = study.cards(rows(root))
            if len(items) != len(TASKS) * len(TOPICS) or any(
                t["score"] is None for t in items
            ):
                raise HTTPException(409, "Оцените все карточки перед сравнением.")
            if not study.record["finished"]:
                study.save({**study.record, "finished": True})
            return {"ok": True}

    @app.get("/api/export")
    def export():
        result = study.state()["comparison"]
        if result is None:
            raise HTTPException(409, "Сравнение ещё недоступно.")
        return JSONResponse(
            result,
            headers={
                "Content-Disposition": 'attachment; filename="memdex-agreement.json"'
            },
        )

    return app


app = create_app(
    assistant=ROUND != "first",
    round_number={"first": 1, "second": 2, "third": 3}[ROUND],
)
