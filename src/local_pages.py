"""Direct effects of quantization and model choice, with matched controls."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.evidence import models


def local(r, dev, model, key, vlm, weight):
    def get(m, k=key):
        return next(x for x in dev if x["method"] == k and x["model"] == m)

    encs = [m for m in r.MODELS if any(a["model"] == m for a in dev)]
    r.start("Сравнение   /   240 запросов dev", "Предсказывает ли рейтинг результат")
    y = r.paragraph(
        134,
        "На Memdex зафиксированы описания и вес OCR. Внешние баллы относятся к исходным моделям авторов. В локальных замерах есть разные варианты квантизации.",
    )
    y = r.title(
        y + 18,
        "Один вариант генерации  ·  " + r.VLMS[vlm] + "  ·  OCR " + str(weight) + "%",
    )
    board = {x["model_id"]: x for x in r.read("experiments/evidence/rusbeir23.csv")}
    mteb = {x["model"]: x for x in r.read("experiments/evidence/mteb_retrieval.csv")}
    rows = []
    for m in encs:
        row = get(m)
        name = models["bge" if m.startswith("bge") else m]
        rows.append(
            [
                r.MODELS[m],
                r.f(board[name]["NDCG@10"]) if name in board else "—",
                r.f(mteb[name]["macro"]) if name in mteb else "—",
                r.f(row["ndcg10"]),
                r.f(row["hit5"]),
                r.f(row["p95_ms"], 1),
            ]
        )
    y = r.table(
        y,
        ["Кодировщик", "BEIR-23", "MTEB-3", "Dev NDCG", "Dev Hit@5", "p95, мс"],
        rows,
        [43, 229, 307, 393, 480, 552],
        selected=[encs.index(model)],
        higher=range(1, 5),
        lower=[5],
        step=17,
        size=9.6,
    )
    y = r.paragraph(
        y,
        "BEIR-23 обозначает средний NDCG@10 по 23 общим задачам rusBEIR-lite. MTEB-3 даёт среднее трёх русских поисковых задач. Для одного семейства BGE приведены те же внешние баллы. Локальные прогоны у этих строк разные.",
        10.6,
    )
    y = r.title(y + 17, "Контроль квантизации  ·  одна модель BGE-M3")
    data = r.js("results/cpu_pair.json")
    body = []
    for m in ["bgecpu", "bge8"]:
        q = data[m]
        body.append(
            [
                "FP32" if m == "bgecpu" else "INT8",
                str(q["linear_int8"]),
                r.f(q["state_bytes"] / 1e9, 2),
                *[r.f(q[k], 1) for k in ("doc_ms", "p50_ms", "p95_ms")],
            ]
        )
    y = r.table(
        y,
        ["CPU", "INT8-слои", "Вес, ГБ", "Док., мс", "p50, мс", "p95, мс"],
        body,
        [43, 205, 284, 379, 464, 552],
        lower=range(2, 6),
        step=21,
    )
    a = data["bgecpu"]["p50_ms"] / data["bge8"]["p50_ms"]
    y = r.paragraph(
        y,
        f"На четырёх потоках CPU медиана кодирования запроса снизилась в {r.f(a, 1)} раза. Измерены 240 запросов по одному и 100 описаний пакетами до 32. Вес означает объём сериализованных параметров. Динамическая квантизация затронула линейные слои. Средний косинус векторов одного описания в двух версиях равен {r.f(data['mean_cosine'])}.",
        10.7,
    )
    if "bgecpu" in encs and "bge8" in encs:
        control = "qwen3vl4_q4_balanced_cyr_small:mix40:dense"
        y = r.compare(
            y + 8,
            [get(m, control) for m in ["bgecpu", "bge8"]],
            ["BGE-M3 CPU FP32", "BGE-M3 CPU INT8"],
        )
        r.paragraph(
            y,
            "Qwen3-VL-4B, Cyrillic Small и 40% OCR. Здесь p95 включает поиск. Выше измерено только кодирование.",
            10.2,
            color=r.dim,
        )
    r.start("Сравнение   /   Варианты генерации", "Что модель записала в индекс")
    y = r.paragraph(
        134,
        "Наличие валидного JSON проверяется отдельно от наполненности полей и точности описания. Режимы получают одинаковую сотню картинок. Для поиска использованы сцена, смысл, примеры применения и теги. Сгенерированные запросы в поиск не попадают.",
    )
    y = r.title(y + 17, "Заполненность полей  ·  число изображений из 100")
    body = []
    for v, label in r.VLMS.items():
        p = Path("results/vlm") / (v + ".parquet")
        if not p.exists() or not any(rec["method"] == v + ":dense" for rec in dev):
            continue
        obs = pq.read_table(p).to_pylist()
        body.append(
            [
                label,
                *[
                    str(sum(bool(x[k]) for x in obs))
                    for k in (
                        "caption",
                        "meaning",
                        "use_cases",
                        "tags",
                        "synthetic_queries",
                    )
                ],
                str(sum(bool((x["safety_labels"] or {}).get("flags")) for x in obs)),
            ]
        )
    y = r.table(
        y,
        ["Вариант", "Сцена", "Смысл", "Ситуации", "Теги", "Запросы", "Флаги"],
        body,
        [43, 215, 275, 359, 415, 487, 552],
        selected=[i for i, x in enumerate(body) if x[0] == r.VLMS[vlm]],
        step=16,
        size=9.6,
    )
    y = r.paragraph(
        y,
        "Флаги показывают наличие хотя бы одной метки безопасности. Пустой список не гарантирует безопасность. Умеренность контента отдельно не проверялась. Для открытого сервиса потребуется самостоятельная проверка модерации на русском и английском языках.",
        10.5,
    )
    y = r.title(y + 18, "Чувствительность к весу надписи")

    def avg(rec):
        return r.f(rec["quality"])

    body = []
    for m in encs:
        body.append(
            [
                r.MODELS[m],
                avg(get(m, vlm + ":dense")),
                *[avg(get(m, vlm + ":mix" + str(k) + ":dense")) for k in [20, 40, 60]],
                avg(get(m, r.source(vlm) + ":dense")),
            ]
        )
    y = r.table(
        y,
        ["Среднее метрик", "0%", "20%", "40%", "60%", "100%"],
        body,
        [43, 233, 311, 392, 473, 552],
        selected=[encs.index(model)],
        higher=range(1, 6),
        step=16,
    )
    r.paragraph(
        y,
        "Среднее объединяет Hit@5, MRR@10, NDCG@10 и Recall@10. Крайние столбцы показывают каждый канал отдельно. Промежуточные используют смесь с указанной долей OCR. В отсутствие одного представления при смешивании остаётся второе.",
        10.3,
        color=r.dim,
    )
    edge_control(r)
    if Path("experiments/vlm_review.csv").exists():
        review(r)


def review(r):
    entries = r.read("experiments/vlm_review.csv")
    variants = sorted(set(x["variant"] for x in entries))
    if len(variants) < 2:
        return
    r.start("Сравнение   /   Проверка описаний", "Где описание меняет шутку")
    y = r.paragraph(
        134,
        "Один ИИ-рецензент оценил 45 обезличенных ответов на заранее выбранных мемах dev. За сцену и смысл выставлялись отдельные оценки от 0 до 2. У всех моделей лишь 3 из 15 шуток получили два балла за смысл. Независимой проверки людьми пока нет.",
    )
    rows = []
    for v in variants:
        group = [x for x in entries if x["variant"] == v]
        rows.append(
            [
                r.VLMS[v],
                str(len(group)),
                *[
                    r.f(np.mean([int(x[k]) for x in group]), 2)
                    for k in ("caption_grade", "meaning_grade")
                ],
                str(sum(int(x["meaning_grade"]) == 0 for x in group)),
            ]
        )
    y = r.table(
        y + 15,
        ["Модель", "Мемы", "Сцена", "Смысл", "Смысл = 0"],
        rows,
        [43, 249, 343, 451, 552],
        higher=[2, 3],
        lower=[4],
    )
    diff = []
    for mid in sorted({x["id"] for x in entries}):
        group = [x for x in entries if x["id"] == mid]
        diff.append(
            (
                max(int(x["meaning_grade"]) for x in group)
                - min(int(x["meaning_grade"]) for x in group),
                mid,
                group,
            )
        )
    for _, mid, group in sorted(diff, reverse=True)[:2]:
        y += 17
        r.picture(mid, 43, y, 144, 159)
        for rec in group:
            r.text(
                201,
                y + 10,
                r.VLMS[rec["variant"]] + "    ·    " + rec["meaning_grade"] + " / 2",
                10.3,
                "M",
                r.teal,
            )
            y = (
                r.paragraph(y + 24, rec["notes"], 9.6, 201, 348, step=12, maxlines=2)
                + 4
            )
    y = r.paragraph(
        y + 16,
        "Здесь показаны примеры с наибольшим расхождением по смыслу. Подробности в experiments/vlm_review.csv.",
        10.3,
        color=r.dim,
    )
    check = Path("results/vlm/repeat20/lfm3_2b_balanced.comparison.json")
    if check.exists():
        rec = r.js(check)
        matches = rec["exact_matches"]
        r.paragraph(
            y + 6,
            f"При повторной генерации LFM3 на {rec['same_inputs']} изображениях дословно совпали {matches['caption']} описаний сцены и {matches['meaning']} трактовок. Фиксированный seed не гарантировал повторения текста. Для расчёта метрик оставлен первый прогон.",
            10.2,
            step=14,
        )


def edge_control(r):
    path = Path("results/rerank/dev.csv")
    if not path.exists():
        return
    rows = r.read(path)
    r.start("Сравнение   /   Пилот реранжирования", "Какова цена второго этапа")
    y = r.paragraph(
        134,
        "Контрольный эксперимент на 240 запросах dev. Первые кандидаты получены моделью BGE-M3 с описанием Qwen3-VL-4B и долей OCR 40%. Здесь использован исходный распознаватель ESlav. Ступень Edge INT8 повторно читает каждую пару на CPU.",
    )
    y = r.title(y + 18, "Пул кандидатов и вес реранкера")
    body = []
    for x in rows:
        top = int(x["top_k"])
        name = str(top) + " · " + r.pc(x["alpha"]) if top else "Без Edge"
        body.append(
            [
                name,
                *[r.f(x[k]) for k in ("hit5", "mrr10", "ndcg10", "recall10")],
                *[r.f(x[k], 1) for k in ("p50_ms", "p95_ms")],
            ]
        )
    y = r.table(
        y,
        ["Пул · вес", "Hit@5", "MRR@10", "NDCG@10", "R@10", "p50, мс", "p95, мс"],
        body,
        [43, 190, 258, 335, 404, 479, 552],
        step=21,
        higher=range(1, 5),
        lower=[5, 6],
    )
    y = r.paragraph(
        y,
        "Оценки Edge и первой стадии стандартизованы отдельно внутри каждого списка, после чего взята взвешенная сумма. При глубине 10 перестановка меняет порядок, но состав первой десятки остаётся прежним. Поэтому Recall@10 в этих строках совпадает.",
        10.6,
    )
    y = r.title(y + 18, "NDCG@10 на dev  ·  доля Edge 50%")
    picks = [x for x in rows if float(x["alpha"]) in (0, 0.5)]
    y = r.bars(
        y + 7,
        [
            (label, float(x["ndcg10"]), False)
            for label, x in (
                zip(
                    [
                        "Исходная смесь",
                        "Проверить 10 кандидатов",
                        "Проверить 20 кандидатов",
                    ],
                    picks,
                    strict=True,
                )
            )
        ],
    )
    base, ten, twenty = picks
    y = r.paragraph(
        y + 10,
        f"С двадцатью кандидатами прирост NDCG@10 относительно исходной смеси составил {r.f(float(twenty['ndcg10']) - float(base['ndcg10']))}. Дополнительный выигрыш при переходе от 10 к 20 составил {r.f(float(twenty['ndcg10']) - float(ten['ndcg10']))}. Одновременно p95 вырос с {r.f(ten['p95_ms'], 0)} до {r.f(twenty['p95_ms'], 0)} мс.",
        10.9,
    )
    y = r.paragraph(
        y + 9,
        "Даже короткий список не укладывается в принятый предел p95 в 50 мс. Перестановка выделена в дополнительный режим. При смене первой стадии метрики и задержка могут измениться. Контроль измерен на фоне других задач ноутбука.",
        10.6,
        color=r.dim,
    )


def shortlist(r, dev, scores, model, key, split):
    r.start("Сравнение   /   " + split, "Какие сочетания стоит сравнить")
    y = r.paragraph(
        134,
        "Для каждого кодировщика показана лучшая по среднему четырёх метрик смесь на dev без ограничения скорости. Отдельно выделена строка выбранной системы с учётом бюджета. Доля надписи указана в процентах. Баллы и p95 ниже относятся к "
        + split
        + ".",
    )
    candidates = {}
    for x in dev:
        if ":mix" in x["method"]:
            candidates.setdefault(x["model"], x["method"])
    pairs = list(candidates.items())
    if (model, key) not in pairs:
        pairs.append((model, key))
    lookup = {(x["model"], x["method"]): x for x in scores}
    body = []
    selected = [pairs.index((model, key))]
    for m, method in pairs:
        x = lookup[m, method]
        label = r.VLMS[method.split(":")[0]] + " · " + method.split(":")[1][3:] + "%"
        body.append(
            [
                r.MODELS[m],
                label,
                *[r.f(x[k]) for k in ("hit5", "mrr10", "ndcg10", "recall10")],
                r.f(x["p95_ms"], 1),
            ]
        )
    y = r.table(
        y + 8,
        [
            "Кодировщик",
            "Генерация · OCR",
            "Hit@5",
            "MRR@10",
            "NDCG@10",
            "R@10",
            "p95, мс",
        ],
        body,
        [43, 272, 322, 381, 449, 500, 552],
        selected=selected,
        higher=range(2, 6),
        lower=[6],
        step=20,
        size=9.0,
    )
    y = r.paragraph(
        y,
        "Cyr означает Cyrillic Small, Cyr M — Medium. Цифры 512 и 960 указывают лимит детектора для профилей ESlav. У короткого промпта используется OCR 960. Генератор в режиме «фото» получает только изображение. При поиске его описание объединяется с распознанной надписью.",
        10.4,
    )
    y = r.title(y + 18, "Качество и время  ·  как принято решение")
    best = next(x for x in dev if ":mix" in x["method"])
    best_dev = next(x for x in dev if x["model"] == model and x["method"] == key)
    y = r.paragraph(
        y,
        f"Максимальное среднее на dev без лимита времени равно {r.f(best['quality'])} у {r.MODELS[best['model']]}. Для рабочего профиля использован бюджет до 1 000 мс на мем и до 50 мс на p95 поиска. Выбран {r.MODELS[model]} со средним {r.f(best_dev['quality'])} на dev и оценкой стоимости {r.f(best_dev['index_ms'], 0)} мс на мем.",
    )
    y = r.paragraph(
        y + 8,
        "Среднее объединяет Hit@5, MRR@10, NDCG@10 и Recall@10. Из доступных смесей в пределах бюджета рассматривались варианты с полным промптом и OCR 512. Отбор проведён до расчёта отложенных метрик. Лучшие строки dev подвержены эффекту многократного выбора.",
        10.7,
    )
    r.paragraph(
        y + 12,
        "Сайт позволяет отфильтровать сочетания по распознавателю, VLM, кодировщику, способу поиска и задержке. Полная таблица с визуальными режимами и без повторов BM25 сохранена в results/"
        + split
        + "/all_procedures.csv.",
        10.2,
        color=r.dim,
    )
