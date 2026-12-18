"""Memdex retrieval with Qwen3-VL-Embedding-2B. Keep direct image trials distinct."""

from pathlib import Path
import pyarrow.parquet as pq
import numpy as np


def page(r, split, scores, model, key, ocr):
    data = Path("results/vision")
    if not (data / (split + ".csv")).exists():
        return
    rows = r.read(data / (split + ".csv"))
    lock = Path("experiments/vision_frozen.json")
    if lock.exists():
        winner = r.js(lock)["method"]
    else:
        winner = next(
            (
                x["method"]
                for x in rows
                if float(x["index_ms"]) <= 1000 and float(x["p95_ms"]) <= 50
            ),
            rows[0]["method"],
        )
    selected = next(x for x in rows if x["method"] == winner)
    all_rows = r.read(r.R / split / "all_procedures.csv")
    rank = 1 + sum(float(x["quality"]) > float(selected["quality"]) for x in all_rows)
    dev = r.read(data / "dev.csv")
    best = next(x for x in dev if x["method"] == winner)
    base = next(
        x
        for x in dev
        if x["mode"] == "image"
        and x["side"] == best["side"]
        and x["dimension"] == best["dimension"]
    )
    r.start("Визуальный поиск   /   " + split, "Qwen3-VL-Embedding-2B")
    y = r.paragraph(
        134,
        f"Этот режим проверен на 100 мемах. На dev лучший из {len(dev)} вариантов прямого поиска Qwen получил {r.f(best['quality'], 4)} по среднему четырёх метрик против {r.f(base['quality'], 4)} по одной картинке при тех же px и D. В общем рейтинге на {split} он занимает {rank}-е место из {r.num(len(all_rows))}.",
    )
    names = {
        "image": "Изображение",
        "joint": "Вместе с OCR",
        "mix20": "20% текста",
        "mix40": "40% текста",
    }
    y = r.title(y + 12, "Визуальный поиск  ·  24 варианта на одних запросах")
    body = []
    for x in sorted(rows, key=lambda a: (a["side"], a["mode"], a["dimension"])):
        label = f"{names[x['mode']]} · {x['side']} · {x['dimension']}"
        body.append(
            [
                label,
                *[
                    r.f(x[k])
                    for k in ("quality", "hit5", "mrr10", "ndcg10", "recall10")
                ],
                *[r.f(x[k], 1) for k in ("index_ms", "p95_ms")],
            ]
        )
    y = r.table(
        y,
        [
            "Режим · px · D",
            "Среднее",
            "Hit@5",
            "MRR@10",
            "NDCG@10",
            "R@10",
            "мс/кадр",
            "p95, мс",
        ],
        body,
        [43, 218, 263, 322, 384, 431, 494, 552],
        step=17.7,
        size=9.15,
        higher=range(1, 6),
        lower=[6, 7],
    )
    r.paragraph(
        y,
        "px — сторона квадрата с тем же лимитом площади. Пропорции картинки сохраняются. D — размерность вектора после обрезки и L2-нормализации. «Вместе с OCR» передаёт текст и картинку на один вход. В смесях процент задаёт вес сходства с надписью. Все надписи получил Cyrillic Small.",
        10.4,
        color=r.dim,
    )
    r.start("Визуальный поиск   /   " + split, "Что даёт само изображение")
    y = r.paragraph(
        134,
        "Теперь сравним визуальный профиль Qwen3-VL-Embedding-2B с той же моделью в качестве текстового кодировщика. Для текстового поиска по смеси использовано описание того же генератора и те же веса, что и у основной системы.",
    )

    def get(m, k):
        return next(x for x in scores if x["model"] == m and x["method"] == k)

    control = get(model, key)
    cases = [get("qv", ocr + ":dense"), get("qv", key), selected, control]
    y = r.compare(
        y + 16,
        cases,
        [
            "Qwen · только OCR",
            "Qwen · OCR и описание",
            "Qwen · визуальный",
            "Основная смесь",
        ],
        [3],
    )
    y = r.title(y + 14, "NDCG@10 по группам запросов")
    qs = {
        x["query_id"]: x
        for x in pq.read_table(
            "data/queries.parquet", filters=[("split", "=", split)]
        ).to_pylist()
    }
    blank = {
        x["id"]
        for x in pq.read_table("data/ocr_ground_truth.parquet").to_pylist()
        if not x["text"]
    }

    def lookup(path, method):
        vals = pq.read_table(
            path, columns=["query_id", "ndcg10"], filters=[("method", "=", method)]
        ).to_pylist()
        assert len(vals) == len(qs)
        return {x["query_id"]: x["ndcg10"] for x in vals}

    vis = lookup(data / (split + "_rankings.parquet"), winner)
    text = lookup(r.R / split / "qv/rankings.parquet", key)
    baseline = lookup(r.R / split / model / "rankings.parquet", key)
    body = []
    for group, label in [
        ("text", "Надпись"),
        ("visual", "Сцена"),
        ("meaning", "Смысл"),
        ("situation", "Ситуация"),
        ("blank", "Без подписи"),
    ]:
        ids = [
            qid
            for qid, q in qs.items()
            if q["query_type"].replace("_extra", "") == group
            or (group == "blank" and q["target_meme_id"] in blank)
        ]
        body.append(
            [
                label,
                str(len(ids)),
                *[
                    r.f(np.mean([values[q] for q in ids]))
                    for values in (vis, text, baseline)
                ],
            ]
        )
    y = r.table(
        y,
        ["Тип запроса", "Запросы", "Визуальный", "Qwen текст", "Основная смесь"],
        body,
        [43, 217, 327, 430, 552],
        across=[[2, 3, 4]],
        step=21,
    )
    y = r.paragraph(
        y,
        "В последнюю группу входят все запросы к мемам без подписи. Она пересекается с тремя предыдущими строками. Основная смесь и дополнительный визуальный режим имеют независимые критерии отбора на dev. Визуальный режим не использует поле CLIP.",
        10.6,
    )
    if split == "test":
        ci = next(
            x
            for x in r.read(r.R / "test/intervals.csv")
            if x["method"] == winner and x["metric"] == "ndcg10"
        )
        y = r.paragraph(
            y + 10,
            f"Разность NDCG@10 визуального режима и основной смеси составила {r.f(ci['minus_selected'])}. Парный 95%-й интервал от {r.f(ci['delta_lo'])} до {r.f(ci['delta_hi'])}.",
            10.7,
        )
    y = r.title(y + 14, "Даты внешних оценок")
    y = r.paragraph(
        y,
        "В MTEB от 17 декабря у этой модели нет русской задачи поиска изображений по тексту. В MMEB файл оценок относится к январю 2026 года. На MSCOCO в направлении текст → изображение авторы сообщили Hit@1 0,773 и NDCG@10 0,885. Эти данные не переносятся напрямую на мемы.",
        10.5,
    )
    r.text(
        43, y + 8, "Карточка Qwen3-VL-Embedding-2B на Hugging Face", 10.4, "M", r.teal
    )
    r.c.linkURL(
        "https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        (43, r.H - y - 11, 490, r.H - y + 4),
        relative=0,
    )


def qv_benchmark(r):
    r.start(
        "Внешняя оценка   /   Проверено 17.12.2026", "Какие данные есть для Qwen3-VL"
    )
    y = r.paragraph(
        134,
        "Для Qwen3-VL-Embedding-2B есть несколько независимых типов задач. Две измеряют поиск изображений по тексту, ещё две посвящены англоязычным видео-мемам. Ни одна из них не воспроизводит поиск по русскоязычным картинкам Memdex.",
    )
    labels = {
        "MSCOCO_t2i": "MSCOCO · текст → фото",
        "VisualNews_t2i": "VisualNews · текст → фото",
        "AVMemeExamT2VRetrieval": "AVMeme · текст → видео",
        "AVMemeExamV2TRetrieval": "AVMeme · видео → текст",
    }
    data = {x["task"]: x for x in r.read("experiments/qv_bench.csv")}
    y = r.title(y + 18, "Первые публикации  ·  2026 год")
    body = []
    for k, label in labels.items():
        rec = data[k]
        date = ".".join(rec["published_utc"][5:].split("-")[::-1])
        body.append(
            [
                label,
                date,
                *[
                    r.f(rec[t])
                    for t in ("Hit@1", "Hit@5", "MRR@10", "NDCG@10", "Recall@10")
                ],
            ]
        )
    y = r.table(
        y,
        ["Набор и направление", "Дата", "Hit@1", "Hit@5", "MRR@10", "NDCG@10", "R@10"],
        body,
        [43, 226, 279, 333, 402, 486, 552],
        step=23,
        size=9.6,
    )
    y = r.paragraph(
        y,
        "Первые две строки взяты из MMEB и предоставлены авторами. Последние две взяты из MTEB. В MMEB применяется экспоненциальная шкала выигрыша. В MTEB приведено поле ndcg_at_10. Задачи различаются составом кандидатов и правилами оценки.",
        10.6,
    )
    y = r.title(y + 18, "Почему в декабре изменилось среднее")
    y = r.paragraph(
        y,
        "В версии от 10 декабря для группы I-RET появилась тринадцатая задача MCMR. Ответа модели для неё в JSON нет. В CSV на этом месте ноль. Проверка истории показала, что оценки всех 36 исходных задач по изображениям остались прежними с 8 января.",
        10.7,
    )
    y = r.table(
        y + 8,
        ["Способ подсчёта", "Знаменатель", "Средний Hit@1"],
        [
            ["Только доступные оценки", "12", "74,85%"],
            ["С нулём для MCMR", "13", "69,09%"],
        ],
        [43, 380, 552],
        step=22,
    )
    y = r.paragraph(
        y,
        "В MTEB от 17 декабря у этой ревизии 454 записи на 151 задаче. Только две включают русский язык, обе дают общий результат сразу для 16 языков. Октябрьские записи ViDoRe касаются документов. Важнее проверить прямой поиск на отложенных запросах Memdex.",
        10.7,
    )
    from src.evidence import hyperlink

    hyperlink(r, y + 10, "Исходный JSON MMEB от 8 января", data["MSCOCO_t2i"]["url"])
    hyperlink(
        r,
        y + 32,
        "Декабрьская таблица MMEB",
        "https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/blob/23bbcbfd673cbeb3ecb3849652bde14b9a8b77db/rankings/image_ranking.csv",
    )
    r.paragraph(
        y + 58,
        "В experiments/qv_bench.csv приведены ссылки на 49 внешних результатов. В experiments/qv_bench.md разобраны изменения рейтинга, даты и языки заданий.",
        10.2,
        color=r.dim,
    )


def mistral_page(r, split, chosen):
    base = Path("results/mistral")
    if (
        not (base / (split + ".csv")).exists()
        or not (Path("results/vision") / (split + ".csv")).exists()
    ):
        return

    def entry(folder):
        lock = Path("experiments") / (folder + "_frozen.json")
        current = r.read(r.R / folder / (split + ".csv"))
        if lock.exists():
            name = r.js(lock)["method"]
        else:
            name = next(
                (
                    x["method"]
                    for x in current
                    if float(x["p95_ms"]) <= 50 and float(x["index_ms"]) <= 1000
                ),
                current[0]["method"],
            )
        return current, next(x for x in current if x["method"] == name)

    mm, ms = entry("mistral")
    qwen, qs = entry("vision")
    r.start("Визуальный поиск   /   " + split, "Лидер MTEB и русские мемы")
    y = r.paragraph(
        134,
        "Mistral-Multimodal-Embed-1B получила лучший средний NDCG@10 среди 44 моделей с результатами на обеих русских задачах XM3600 и XFlickr. Обе записи датированы 12 декабря 2026 года. Авторы отдельно оговаривают ограничения на изображениях с большим объёмом текста.",
    )
    y = r.title(y + 12, "Сравнение без генерации описания")
    names = {"image": "Фото", "mix20": "Фото + 20% OCR", "mix40": "Фото + 40% OCR"}
    cases = []
    for mode in names:
        for name, rows in [
            ("Mistral", mm),
            (
                "Qwen",
                [x for x in qwen if x["dimension"] == "2048" and x["side"] == "512"],
            ),
        ]:
            x = next(a for a in rows if a["mode"] == mode)
            cases.append(
                [
                    name + " · " + names[mode],
                    *[r.f(x[k]) for k in ("hit5", "mrr10", "ndcg10", "recall10")],
                    r.f(x["index_ms"], 1),
                    r.f(x["p95_ms"], 1),
                ]
            )
    y = r.table(
        y,
        ["Метод", "Hit@5", "MRR@10", "NDCG@10", "R@10", "мс/кадр", "p95, мс"],
        cases,
        [43, 227, 290, 357, 413, 489, 552],
        higher=range(1, 5),
        lower=[5, 6],
        step=21,
        size=9.35,
    )
    y = r.paragraph(
        y,
        "Для Mistral используется штатный размер 448 и вектор длиной 1 024. Для Qwen выбраны лимит площади 512² и полная размерность 2 048. Указанная доля OCR применяется к сходству с текстом. При пустой надписи остаётся только изображение. Настройки разрешения у моделей различаются.",
        10.6,
    )
    y = r.title(y + 14, "Сравнение на валидационной сотне")
    y = r.compare(
        y, [ms, qs, chosen], ["Картинка · Mistral", "Картинка · Qwen", "Основная смесь"]
    )
    y = r.paragraph(
        y,
        "На dev Mistral без OCR превзошла все 24 варианта Qwen по четырём метрикам поиска, времени индексации и p95 запроса. Для полного каталога выбран один прямой визуальный индекс Mistral. В режиме валидации сохранены обе модели.",
        10.7,
    )
    if split == "test":
        intervals = {
            x["method"]: x
            for x in r.read(r.R / "test/intervals.csv")
            if x["metric"] == "ndcg10"
        }
        ci = intervals[ms["method"]]
        y = r.paragraph(
            y + 8,
            f"NDCG@10 Mistral относительно основной смеси изменился на {r.f(ci['minus_selected'])}. Парный 95%-й интервал разности от {r.f(ci['delta_lo'])} до {r.f(ci['delta_hi'])}. Обе визуальные модели используют собственные индексы. Поле CLIP зарезервировано для команды.",
            10.6,
        )
    from src.evidence import hyperlink

    hyperlink(
        r,
        y + 10,
        "Карточка и ограничения Mistral-Multimodal-Embed-1B",
        "https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
    )
