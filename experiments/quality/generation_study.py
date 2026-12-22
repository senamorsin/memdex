"""Generate a fresh, fixed set for blind human and model comparison."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import httpx

from experiments.quality.generation_eval import STYLE, make_draft, timed, write
from src import flux_bridge

FIRST = (
    "Опоздал на автобус",
    "Кот на созвоне",
    "Зарядка один процент",
    "Очередь в столовой",
    "Ночной холодильник",
    "Робот на каникулах",
    "Потерянный носок",
    "Собака за рулём",
    "Защита диплома",
    "Пропал интернет",
    "Улитка на гонках",
    "Чат без ответа",
    "Снег в апреле",
    "Понедельник в офисе",
    "Утка в метро",
    "Контрольная без подготовки",
    "Пицца на двоих",
    "Кофе убежал",
    "Ежик в парикмахерской",
    "Последний кусок торта",
)
SECOND = (
    "Хомяк в спортзале",
    "Проспал экзамен",
    "Сломался принтер",
    "Шахматы с гусём",
    "Дождь после мойки",
    "Зайцем в трамвае",
    "Пингвин на пляже",
    "Слишком острый суп",
    "Курьер заблудился",
    "Бобёр на стройке",
    "Пустая копилка",
    "Обед за клавиатурой",
    "Пчела в цветочном магазине",
    "Сосед учится играть на скрипке",
    "Мороженое растаяло",
    "Аквариум в самолёте",
    "Блины прилипли",
    "Пёс у ветеринара",
    "Разбудил весь подъезд",
    "Рыбак поймал ботинок",
)
ROUND = os.getenv("MEMDEX_STUDY", "first")
ROOT, TOPICS = {
    "first": (Path("results/generation_study"), FIRST),
    "second": (Path("results/generation_study_2"), SECOND),
}[ROUND]


def render(queue, socket):
    renderer = flux_bridge.Flux(socket)
    try:
        for row in iter(queue.get, None):
            i = row["index"]
            row["flux_prompt"] = flux_bridge.build_scene(row["prompt"], STYLE)
            try:
                output, seconds = timed(
                    renderer, row["prompt"], row["caption"], STYLE, topic=row["topic"]
                )
                (ROOT / f"{i:02}-bg.png").write_bytes(output.background)
                (ROOT / f"{i:02}.png").write_bytes(output.png)
                row["render_s"] = seconds
            except (RuntimeError, ValueError, httpx.HTTPError) as exc:
                row["error"] = "render:" + type(exc).__name__
                if isinstance(exc, httpx.HTTPStatusError):
                    row["http_status"] = exc.response.status_code
            path = ROOT / f"{i:02}.json"
            temp = path.with_suffix(".tmp")
            write(temp, row)
            temp.replace(path)
            print(i, "render", row.get("render_s", row.get("error")), flush=True)
    finally:
        renderer.close()


def generate():
    ROOT.mkdir(exist_ok=True, parents=True, mode=0o700)
    # Use one worker only, reserving the primary card for interactive jobs.
    socket = os.getenv("MEMDEX_FLUX_FALLBACK_SOCKET") or os.environ["MEMDEX_FLUX_SOCKET"]
    queue = Queue()
    with ThreadPoolExecutor(max_workers=1) as executor:
        worker = executor.submit(render, queue, socket)
        try:
            for i, topic in enumerate(TOPICS, 1):
                row = make_draft(ROOT, i, topic)
                if "render_s" not in row and "error" not in row:
                    queue.put(row)
        finally:
            queue.put(None)
        worker.result()


if __name__ == "__main__":
    generate()
