"""Generate a team-facing PDF directly from the validated Memdex tables."""

import csv
import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from experiments.validation5000_metrics import RUN

W, H = A4
L = 42
R = W - L
WIDTH = R - L
INK = "#171717"
NOTE = "#494F4C"
RULE = "#C8CFCC"
ACCENT = "#1F6F5F"
ORDER = ("none", "edge", "bge", "chopper", "jina")
LABELS = {
    "none": "Без реранкера",
    "edge": "Edge 150M",
    "bge": "BGE v2-m3",
    "chopper": "Chopper 0.31B",
    "jina": "Jina v3",
    "edge_current": "Edge на сайте",
}
for family, suffix in (("normal", ""), ("bold", "-Bold")):
    pdfmetrics.registerFont(
        TTFont(family, "/usr/share/fonts/truetype/dejavu/DejaVuSans" + suffix + ".ttf")
    )


def num(x, prec=2):
    return f"{float(x):.{prec}f}".replace(".", ",").replace("-", "−")


def pct(x):
    return num(float(x) * 100)


def data(file, **filters):
    with (RUN / file).open() as f:
        return {
            r["model"]: r
            for r in csv.DictReader(f)
            if all(r[k] == v for k, v in filters.items())
        }


def string(x, y, s, size=10, b=False, color=INK, right=False):
    face = "bold" if b else "normal"
    s = str(s)
    width = pdfmetrics.stringWidth(s, face, size)
    assert (
        L - 1 <= x - (width if right else 0)
        and x + (0 if right else width) <= R + 1
        and y <= H - 25
    ), (s, width, x, y)
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    (c.drawRightString if right else c.drawString)(x, H - y, s)


def rule(y, x1=L, x2=R, color=RULE, width=0.55):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x1, H - y, x2, H - y)


def para(y, s, size=10.4, color=NOTE):
    for line in simpleSplit(s, "normal", size, WIDTH - 2):
        string(L, y, line, size, color=color)
        y += size * 1.48
    return y


def page(index, section, title):
    string(L, 40, "Memdex", 12, True, ACCENT)
    string(R, 40, section, 10, color=NOTE, right=True)
    rule(54)
    string(L, 91, title, 20, True)
    rule(H - 51)
    string(
        L, H - 32, "Валидация на 5 000 мемах     /     18 декабря 2026", 9, color=NOTE
    )
    string(R, H - 32, f"{index}  /  4", 9, color=NOTE, right=True)


def sub(y, title):
    string(L, y, title, 12.5, True)


def table(y, heads, rows, widths, step=22, size=9.4):
    assert sum(widths) <= WIDTH + 1
    rule(y, width=0.85, color=NOTE)
    x = L
    for i, (label, w) in enumerate(zip(heads, widths, strict=True)):
        assert pdfmetrics.stringWidth(label, "bold", size - 0.4) < w - 3, (label, w)
        string(x + w - 1 if i else x, y + 15, label, size - 0.4, True, right=bool(i))
        x += w
    y += 23
    rule(y)
    for row in rows:
        x = L
        for i, (label, w) in enumerate(zip(row, widths, strict=True)):
            assert pdfmetrics.stringWidth(str(label), "normal", size) < w - 3, (
                label,
                w,
            )
            string(x + w - 1 if i else x, y + step * 0.68, label, size, right=bool(i))
            x += w
        y += step
    rule(y, width=0.85, color=NOTE)
    return y


def forest(y, items):
    # Percentage-point effects against the fixed Edge profile.
    names = ("bge", "chopper", "jina")
    ext = max(abs(float(items[k][f])) * 100 for k in names for f in ("lo", "hi"))
    limit = max(0.5, math.ceil(ext * 2) / 2)
    a, b = L + 118, R - 140
    center = (a + b) / 2

    def coord(v):
        return center + (b - a) * 0.5 * float(v) * 100 / limit

    for i in (-1, 0, 1):
        x = center + i * (b - a) / 2
        c.setStrokeColor(HexColor("#858C89" if i == 0 else RULE))
        c.setLineWidth(0.7)
        c.line(x, H - y - 4, x, H - y - 79)
        s = num(i * limit, 1)
        string(
            x - pdfmetrics.stringWidth(s, "normal", 8.7) / 2, y + 91, s, 8.7, color=NOTE
        )
    for j, k in enumerate(names):
        yy = y + 17 + 25 * j
        row = items[k]
        string(L, yy + 3, LABELS[k], 9.5)
        rule(yy, coord(row["lo"]), coord(row["hi"]), NOTE, 1.1)
        c.setFillColor(HexColor(INK))
        c.circle(coord(row["delta"]), H - yy, 2.7, fill=1, stroke=0)
        string(
            R,
            yy + 3,
            f"{pct(row['delta'])}   [{pct(row['lo'])} … {pct(row['hi'])}]",
            9,
            right=True,
        )
    return y + 115


def link(y, title, url):
    string(L, y, title, 9.3, True, ACCENT)
    c.linkURL(
        url,
        (L, H - y - 3, L + pdfmetrics.stringWidth(title, "bold", 9.3), H - y + 11),
        relative=0,
        thickness=0,
    )


def quality_table(y, rows, keys=ORDER):
    return table(
        y,
        ["Модель", "Hit@1", "Hit@4", "Hit@10", "Hit@12", "MRR@10", "NDCG@10"],
        [
            [
                LABELS[k],
                *[pct(rows[k][f"hit@{v}"]) for v in (1, 4, 10, 12)],
                num(rows[k]["mrr@10"], 4),
                num(rows[k]["ndcg@10"], 4),
            ]
            for k in keys
        ],
        [117, 51, 55, 61, 62, 76, 89],
    )


def main():
    global c
    test = data("comparison.csv", group="test")
    times = data("timings.csv")
    fixed_delta = data("deltas.csv", group="test", baseline="edge", metric="hit@12")
    tuned = data("selected_metrics.csv", group="test")
    reviewed = data("selected_metrics.csv", group="test_reviewed")
    choices = json.loads((RUN / "selected.json").read_text())
    leader = choices["dev_winner"]
    best = LABELS[leader]
    tags = json.loads(Path("data/full/facets.json").read_text())
    sources = json.loads((RUN / "leaderboards.json").read_text())
    assert all(int(test[k]["n"]) == 2000 and int(times[k]["n"]) == 50 for k in ORDER)
    assert all(test[k]["hit@100_count"] == "1992" for k in ORDER)
    assert (test["edge"]["hit@12_count"], test["none"]["hit@12_count"]) == (
        "1950",
        "1938",
    )
    c = Canvas(str(RUN / "Memdex-5000.pdf"), pagesize=A4, pageCompression=1)
    c.setTitle("Memdex · 5 000 запросов и четыре реранкера")
    c.setAuthor("Memdex")
    page(1, "Поиск и первая страница", "С BGE поиск вчетверо быстрее, чем с Edge")
    y = para(
        119,
        "Для сайта рекомендуем BGE с весом 75% и свободным первым местом. На отложенных запросах Hit@1 вырос с 83,90 до 89,90%. При равных настройках поиск с BGE занял 120 мс вместо 483 мс с Edge. На этапе отбора кандидатов Hit@100 равен 99,60%.",
    )
    sub(y + 15, "Что изменилось при замене одной модели")
    y = table(
        y + 30,
        ["Модель", "Hit@4", "Hit@12", "MRR@10", "NDCG@10", "Ответ, мс", "p95, мс"],
        [
            [
                LABELS[k],
                pct(test[k]["hit@4"]),
                pct(test[k]["hit@12"]),
                num(test[k]["mrr@10"], 4),
                num(test[k]["ndcg@10"], 4),
                num(times[k]["ready_ms"], 1),
                num(times[k]["ready_ms_p95"], 1),
            ]
            for k in ORDER
        ],
        [105, 51, 58, 70, 78, 79, 70],
    )
    y = para(
        y + 19,
        "Hit указан в процентах. Чем выше Hit, MRR и NDCG, тем лучше. Время от строки до JSON измерено после прогрева на 50 запросах dev, по одному за раз. Меньшее время лучше. Сеть и загрузка изображений в браузере исключены.",
        9.2,
    )
    y = para(
        y + 9,
        "Здесь у каждой модели вес 25% и одно и то же первое место. Реранкеры могут переставлять только позиции 2–20. Поэтому Hit@1 у всех равен 83,90%.",
        9.2,
    )
    sub(y + 21, "Изменение Hit@12 относительно Edge, процентные пункты")
    y = forest(y + 33, fixed_delta)
    y = para(
        y,
        "Точка показывает разницу на тех же 2 000 запросах. Отрезок и числа в скобках показывают парный 95%-й интервал бутстрэпа по запросам, 5 000 повторов. Если интервал включает ноль, уверенного преимущества по этой метрике нет.",
        9.2,
    )
    sub(y + 20, "Что даёт настройка на dev")
    y = para(
        y + 42,
        f"По среднему пяти метрик на dev лидирует {best}. На тесте у Jina Hit@1 выше, чем у BGE, всего на 0,25 п. п. Парный 95%-й интервал разницы от −0,65 до +1,15 п. п. включает ноль. BGE отвечает быстрее и возвращает на первую страницу ещё два исходных мема.",
    )
    y = para(
        y + 6,
        "Запросы синтетические. Разметка задаёт один целевой мем на запрос. Другие подходящие мемы не оценены. Эти числа измеряют поиск исходной картинки и не определяют полезность всей выдачи.",
        9.4,
    )
    assert y < 795, y
    c.showPage()

    page(2, "Подбор параметров", "Первое место и вес реранкера")
    y = para(
        119,
        "После первого замера Edge зафиксировали дополнительный эксперимент. Только на 3 000 запросах dev перебрали веса 0, 10, 25, 40, 55, 75 и 100% и два режима первого места. Для оценки взяли среднее Hit@1, Hit@4, Hit@12, MRR@10 и NDCG@10 в шкале от 0 до 1.",
    )
    y = table(
        y + 10,
        ["Реранкер", "Вес, %", "Первое место", "Среднее, dev", "Среднее, test"],
        [
            [
                LABELS[k],
                num(choices[k]["alpha"] * 100, 0),
                "закреплено" if choices[k]["keep_first"] else "свободно",
                num(choices[k]["objective"], 4),
                num(tuned[k]["objective"], 4),
            ]
            for k in ORDER[1:]
        ],
        [115, 70, 110, 110, 106],
        step=20,
    )
    sub(y + 29, "Отложенные 2 000 запросов после настройки")
    order = ("none", "edge_current", *ORDER[1:])
    y = quality_table(y + 42, tuned, order)
    sub(y + 29, "Из них 210 пар с визуальной проверкой")
    y = quality_table(y + 42, reviewed, order)
    y = para(
        y + 20,
        "В обеих таблицах Hit указан в процентах. Строка «Edge на сайте» сохраняет старые параметры. Остальные строки с названиями моделей используют настройки из верхней таблицы. Без реранкера порядок определяют только поисковые каналы.",
        9.3,
    )
    y = para(
        y + 7,
        "На проверенной части одна пара меняет Hit примерно на 0,48 процентного пункта. Просмотр подтверждает соответствие пары. Запросы при этом не становятся независимыми пользовательскими оценками.",
        9.3,
    )
    assert y < 795, y
    c.showPage()

    page(3, "Скорость и доступность", "Время ответа и влияние фильтрации")
    y = para(
        119,
        "На RTX 5060 Laptop с 8 ГБ и Ryzen 7 260 сравнили одни и те же 50 запросов dev после прогрева. Замер включает нормализацию, два эмбеддинга, поиск на 5 000 изображениях, реранжирование, фильтрацию и сборку JSON для сайта, до 100 карточек.",
    )
    y = table(
        y + 9,
        [
            "Модель",
            "Кодирование",
            "Поиск",
            "Реранкер",
            "Сборка",
            "Среднее",
            "p50",
            "p95",
        ],
        [
            [
                LABELS[k],
                *[
                    num(times[k][key], 1)
                    for key in (
                        "encode_ms",
                        "retrieve_ms",
                        "rerank_ms",
                        "finish_ms",
                        "ready_ms",
                        "ready_ms_p50",
                        "ready_ms_p95",
                    )
                ],
            ]
            for k in ORDER
        ],
        [96, 82, 47, 63, 54, 63, 53, 53],
        step=21,
        size=9,
    )
    y = para(
        y + 18,
        "Везде миллисекунды, меньше лучше. Этапы приведены в среднем. p50 и p95 относятся к полному ответу. Очередь, запись журнала, HTTP и отрисовка не входят. Для теста использовали закреплённое первое место и вес 25%.",
        9.3,
    )
    y = para(
        y + 7,
        "Edge работал на CPU в INT8 пакетами по 4 пары. BGE обрабатывал пары на GPU в FP16. Chopper и Jina читали по 20 документов совместно на GPU в BF16. Для Edge и BGE предел 128 токенов на пару, для двух остальных — на документ.",
        9.3,
    )
    sub(y + 21, "Как меняется первая страница с фильтром сайта")
    stream = data("moderated.csv", group="test", stage="selected")
    eligible = data("moderated.csv", group="test_eligible", stage="selected")
    nbr = eligible["edge"]["n"]
    y = para(
        y + 42,
        f"При настройках со страницы 2 оцениваем Hit@12 после исключения скрытых карточек из тех же списков. В тесте из 2 000 целей доступны {nbr}. Скрытую цель учитываем как промах в общей выборке и исключаем из знаменателя последнего столбца.",
        9.5,
    )
    y = table(
        y + 9,
        [
            "Модель",
            "До фильтра, %",
            "После, %",
            "Найдено из 2 000",
            f"Из {nbr} целей, %",
        ],
        [
            [
                LABELS[k],
                pct(tuned[k]["hit@12"]),
                pct(stream[k]["hit@12"]),
                stream[k]["hit@12_count"],
                pct(eligible[k]["hit@12"]),
            ]
            for k in ORDER
        ],
        [114, 97, 76, 115, 109],
        step=19,
    )
    sub(y + 26, "Теги на основной коллекции")
    count = tags["coverage"]
    y = para(
        y + 47,
        f"Из {tags['total']:,} изображений доступны {tags['visible']:,}. Аудитория указана у {count['audience']:,} мемов. Настроение указано у {count['mood']:,}. Шаблон распознан у {count['templates']:,}. Явных меток 18+ — {count['adult']}. На проверку отложено {tags['review']:,}.".replace(",", " "),
        9.8,
    )
    y = para(
        y + 5,
        "Сомнительные изображения скрыты без автоматического присвоения 18+. Описания Qwen3-VL и распознанный текст могут содержать ошибки. Теги не добавлялись в эмбеддинги и не использовались для настройки поиска.",
        9.3,
    )
    assert y < 795, y
    c.showPage()

    page(4, "Источники и ограничения", "Почему реранкер не решает все ошибки")
    y = para(
        119,
        "До реранжирования 1 938 целей уже были на первой странице. Ещё 19 были на местах 13–20, 35 на местах 21–100 и 8 за пределами сотни. Даже идеальная перестановка первых 20 ограничена 97,85% попаданий. Исходная версия Edge добавила 13 целей и вытеснила одну.",
    )
    sub(y + 16, "Где исходный профиль Edge теряет нужный мем")
    keys = (
        "test_words_1",
        "test_words_2-3",
        "test_words_4+",
        "test_auto",
        "test_reviewed",
    )
    parts = [data("comparison.csv", group=g)["edge"] for g in keys]
    y = table(
        y + 30,
        ["Запросы теста", "Число", "Hit@1", "Hit@12", "Hit@100", "MRR@10"],
        [
            [
                title,
                row["n"],
                pct(row["hit@1"]),
                pct(row["hit@12"]),
                pct(row["hit@100"]),
                num(row["mrr@10"], 4),
            ]
            for title, row in zip(
                (
                    "Одно слово",
                    "Два или три слова",
                    "Четыре и более",
                    "Авторазметка",
                    "С проверкой",
                ),
                parts,
                strict=True,
            )
        ],
        [163, 58, 66, 69, 76, 79],
        step=19,
    )
    y = para(
        y + 17,
        "Hit в процентах. Первые три строки делят запросы по длине, последние две — по способу проверки. Шесть из восьми промахов в топ‑100 пришлись на запросы из двух или трёх слов. В тесте лишь 20 однословных запросов, хотя в журнале медиана длины запроса равна одному слову.",
        9.1,
    )
    sub(y + 14, "Откуда взялись кандидаты")
    y = para(
        y + 36,
        "В выгрузке MTEB от 18 декабря 2026 года на RuBQ поиск абзацев на русском дал MAP@1000 0,81548 у Chopper, 0,79011 у Jina и 0,77060 у Edge. Для Edge в таблице другая ревизия весов. Chopper занял первое место среди 210 записей этой задачи.",
        9.5,
    )
    y = para(
        y + 6,
        "По rusBEIR-lite для FRIDA и 20 кандидатов средний NDCG@10 на 23 задачах составил 0,50379 без реранкера, 0,54639 с BGE и 0,53521 с Qwen3-Reranker-0.6B. У 4B и 8B значения 0,55988 и 0,56115. Снимок от 11 декабря, сами строки относятся к июню–августу. Qwen в этот локальный прогон не входил.",
        9.5,
    )
    link(y + 6, "MTEB · снимок результатов", sources["mteb"]["source"])
    link(
        y + 23,
        "rusBEIR-lite · таблица результатов",
        sources["rusBEIR-lite"][0]["source"],
    )
    sub(y + 54, "Что ограничивает выводы")
    y = para(
        y + 76,
        "В каждой части по одному запросу на мем. Между dev и test нет общих групп pHash. Большая часть запросов сгенерирована LFM3-VL по картинке и OCR. Автоотбор учитывал совпадения со словами из поискового индекса, что могло завысить качество.",
        9.5,
    )
    y = para(
        y + 6,
        "MRR@10 учитывает обратное место исходного мема. NDCG@10 уменьшает вес поздних позиций логарифмически. Для одного целевого ID Recall@10 совпадает с Hit@10. Следующая проверка требует независимых запросов и оценок нескольких релевантных мемов.",
        9.5,
    )
    y = para(
        y + 6,
        "Профили, версии весов, списки кандидатов, выбранные настройки, позиции и парные интервалы сохранены в results/validation5000. У Jina v3 лицензия CC BY-NC 4.0, что важно при коммерческом применении.",
        9.1,
    )
    assert y < 795, y
    c.showPage()
    c.save()


if __name__ == "__main__":
    main()
