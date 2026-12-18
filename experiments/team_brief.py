"""Generate the editable, self-contained Memdex team brief from local measurements.

Run with PYTHONPATH=.venv/team-doc-libs .venv/bin/python -m experiments.team_brief.
The optional --full flag requires the completed Drive index audit.
"""

import csv
import json
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Mm, Pt, RGBColor

from src.leaders import production_plan
from src.report import f, num

R = Path("results")
OUT = R / "team"
TITLE = "Memdex-team"
INK = "142738"
GREY = "42586B"
ACCENT = "214EAF"
RULE = "ACC1D6"
SOFT = "EDF3FD"
PAGE = 174


def rows(p):
    with open(p) as inp:
        return list(csv.DictReader(inp))


def data(p):
    return json.loads(Path(p).read_text())


def xml(element, **attrs):
    child = OxmlElement("w:" + element)
    for k, v in attrs.items():
        child.set(qn("w:" + k), str(v))
    return child


def style(p, before=0, after=0, height=14):
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = Pt(height)
    return p


def write(p, value, size=11, bold=False, color=INK, face="Arial"):
    run = p.add_run(value)
    run.font.name = face
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    return run


def para(
    value, size=11, color=INK, bold=False, before=0, after=6, height=15, face="Arial"
):
    p = style(doc.add_paragraph(), before, after, height)
    write(p, value, size, bold, color, face)
    return p


def section(label):
    para(label, size=14, bold=True, before=8, after=4, height=18)


def chapter(number, label, title, lead):
    if number != 1:
        doc.add_page_break()
    para(f"0{number}    /    " + label.upper(), 9.2, ACCENT, True, after=6, height=12)
    p = style(doc.add_paragraph(style="Heading 1"), after=7, height=31)
    write(p, title, 24, True)
    para(lead, 12, GREY, after=7, height=16.5)


def note(value):
    p = para(value, size=10.6, before=6, after=6, height=14.5)
    fmt = p._p.get_or_add_pPr()
    edges = xml("pBdr")
    edges.append(xml("left", val="single", sz="17", space=7, color=ACCENT))
    fmt.append(edges)
    p.paragraph_format.left_indent = Pt(10)


def tbl(header, body, widths, numeric=(), bold=(), size=10.5, height=13.7):
    assert sum(widths) == PAGE
    table = doc.add_table(rows=0, cols=len(widths))
    table.autofit = False
    for col, w in zip(table.columns, widths, strict=True):
        col.width = Mm(w)
    pr = table._tbl.tblPr
    border = xml("tblBorders")
    for pos in ("top", "bottom", "insideH"):
        border.append(
            xml(
                pos,
                val="single",
                sz=6 if pos != "insideH" else 3,
                color=RULE if pos != "insideH" else "DBE4ED",
            )
        )
    pr.append(border)
    mar = xml("tblCellMar")
    for name, val in (("left", 80), ("right", 80), ("top", 81), ("bottom", 81)):
        mar.append(xml(name, w=val, type="dxa"))
    pr.append(mar)
    for i, vals in enumerate([header] + body):
        row = table.add_row()
        if not i:
            row._tr.get_or_add_trPr().append(xml("tblHeader"))
        for j, (cell, v, w) in enumerate(zip(row.cells, vals, widths, strict=True)):
            cell.width = Mm(w)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if not i:
                cell._tc.get_or_add_tcPr().append(xml("shd", fill=SOFT))
            p = style(cell.paragraphs[0], height=height)
            if j in numeric:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            write(
                p,
                str(v),
                size if i else min(size, 9.3),
                not i or (i - 1, j) in bold,
                INK if i else GREY,
            )
    return table


def link(p, label, url):
    rel = p.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    tag = OxmlElement("w:hyperlink")
    tag.set(qn("r:id"), rel)
    a = write(p, label, 10, True, ACCENT)
    a.underline = True
    tag.append(a._r)
    p._p.append(tag)


def start():
    global doc
    doc = Document()
    doc.core_properties.author = "Команда Memdex"
    doc.core_properties.title = "Memdex · Выбор моделей и интеграция поиска"
    doc.core_properties.subject = "Результаты валидации и план интеграции"
    doc.core_properties.comments = ""
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(0)
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.top_margin = Mm(22)
    sec.bottom_margin = Mm(19)
    sec.left_margin = sec.right_margin = Mm(18)
    sec.header_distance = Mm(9)
    sec.footer_distance = Mm(9)
    for obj, top in ((sec.header, True), (sec.footer, False)):
        p = style(obj.paragraphs[0], height=17)
        p.style = doc.styles["Normal"]
        p.paragraph_format.tab_stops.add_tab_stop(Mm(PAGE - 1), WD_TAB_ALIGNMENT.RIGHT)
        write(
            p,
            "memdex" if top else "Сириус    /    Мультимодальный поиск мемов",
            14 if top else 9,
            top,
            ACCENT if top else GREY,
        )
        if top:
            write(
                p,
                "\tДЛЯ КОМАНДЫ     /     "
                + datetime.now(ZoneInfo("Europe/Moscow")).strftime("%d.%m.%Y"),
                9,
                True,
                GREY,
            )
        else:
            write(p, "\t", 9, False, GREY)
            p._p.append(xml("fldSimple", instr="PAGE"))
            write(p, "  /  3", 9, False, GREY)
        edges = xml("pBdr")
        edges.append(
            xml("bottom" if top else "top", val="single", sz=6, color=RULE, space=3)
        )
        p._p.get_or_add_pPr().append(edges)


def decision(plan, dev):
    chapter(
        1,
        "Решение",
        "Как Memdex ищет мемы",
        "Для каталога выбраны два основных способа поиска. Основной объединяет надпись и описание шутки. Визуальный сравнивает запрос напрямую с картинкой.",
    )
    section("Как устроен основной поиск")
    para(
        "Детектор PP-OCRv5 Mobile находит надпись, PP-OCRv6 Cyrillic Small читает её. Qwen3-VL-4B-Instruct в 4-битной версии Q4_K_M описывает сцену, смысл и ситуации. Giga-Embeddings-instruct 3,45B NF4 кодирует запрос, надпись и описание."
    )
    note(
        "Оценка мема = 40% сходства с надписью + 60% сходства с описанием. Если надписи нет, весь вес получает описание."
    )
    section("Лидеры на 240 запросах для выбора модели (dev)")
    top = plan["leaders"]
    body = []
    for role, model, goal in [
        ("quality", "Qwen3.5-2B + Giga", "Без лимита"),
        ("budget", "Qwen3-VL-4B + Giga", "До 1 с / 50 мс"),
        ("image", "Mistral MM 1B", "По картинке"),
    ]:
        x = top[role]
        body.append(
            [model, goal, f(x["quality"], 4), f(x["p95_ms"], 1), f(x["index_ms"], 1)]
        )
    tbl(
        ["Модель или связка", "Условие", "Среднее", "p95, мс", "мс/мем"],
        body,
        [54, 37, 29, 25, 29],
        numeric=(2, 3, 4),
        bold=[(0, 2), (2, 3), (2, 4)],
    )
    para(
        "Жирным выделены лучшие значения столбцов. В среднее с равным весом входят Hit@5, MRR@10, NDCG@10 и Recall@10. p95 — время, в которое укладывается 95% прогретых запросов без HTTP. Последний столбец суммирует время стадий индексации одного мема.",
        9.6,
        GREY,
        before=6,
        height=12.8,
    )
    section("Почему выбрали именно эти модели")
    para(
        f"Из {num(len(dev))} вариантов в бюджет вошли 899. Для RTX 5060 Laptop с 8 ГБ задали пределы 1 с на мем и 50 мс на запрос по p95. Связка Qwen3-VL-4B и Giga заняла первое место в этих пределах и третье в общем зачёте. Поэтому она включена по умолчанию."
    )
    n = data("data/full/memes.json")["status"]["kept"]

    def hours(x):
        return f(n * float(x["index_ms"]) / 3_600_000, 2)

    para(
        f"Без лимита выиграла Qwen3.5-2B. По скорости на dev подготовка {num(n)} мемов заняла бы {hours(top['quality'])} ч против {hours(top['budget'])} ч у основного варианта. Это прогноз для одной связки без загрузки моделей и дополнительных индексов."
    )
    para(
        "Mistral-Multimodal-Embed-1B выиграла среди 27 вариантов прямого поиска. Она обошла все 24 варианта Qwen3-VL-Embedding-2B по каждой из четырёх метрик, быстрее индексировала картинки и отвечала на запросы. Для прямого поиска по изображениям оставили Mistral."
    )
    note(
        "Qwen3-VL-4B описывает мем один раз при индексации. Qwen3-VL-Embedding-2B кодирует саму картинку для прямого поиска. Это разные модели с разными задачами."
    )
    section("Откуда взялись кандидаты")
    para(
        "На 17 декабря 2026 года сверены даты и версии внешних результатов. В MTEB Mistral лидировала среди 44 моделей на двух русских задачах поиска изображений. Локально проверили 26 конфигураций OCR, 10 вариантов генерации описаний и 11 вариантов текстового кодирования.",
        10.4,
        height=14,
    )
    p = style(doc.add_paragraph(), before=2, height=14)
    for i, (label, url) in enumerate(
        [
            (
                "MTEB · 17.12",
                "https://huggingface.co/datasets/mteb/results/tree/26940fe37a6d1cb611fa8e850499122cb80a2b52",
            ),
            (
                "rusBEIR-lite · 11.12",
                "https://huggingface.co/spaces/sergeyzh/rusBEIR-lite/blob/a8fb7255285e52ef1eefbecd0399cb4a1517db2e/results.jsonl",
            ),
            (
                "RU OCR Benchmark Hard · 13.12",
                "https://huggingface.co/datasets/metrika-labs/ru-ocr-benchmark-hard/blob/99dfa26fade698908d2562a6105f04f73809a4ab/README.md",
            ),
        ]
    ):
        if i:
            write(p, "       ", 10)
        link(p, label, url)


def evaluation(plan):
    chapter(
        2,
        "Валидация",
        "Сколько запросов сработало",
        "На 160 отложенных запросах Mistral показала подходящий мем в первой пятёрке 142 раза, основной поиск — 134 раза. В обоих случаях поиск шёл по одним и тем же 100 изображениям.",
    )
    para(
        "Из yaneivan/memes_caption взяли 60 мемов, из foldl/rumeme-desc — 40. Для каждого составили четыре запроса. Для 15 мемов без подписи запрос по надписи заменили вторым вопросом по смыслу. Для выбора настроек использовали 240 запросов к 60 мемам (dev). Остальные 160 запросов к 40 мемам оставили для оценки (test)."
    )
    section("Сравнение на test")
    rows_test = {
        (x["model"], x["method"]): x for x in rows(R / "test/all_procedures.csv")
    }
    main = plan["leaders"]["budget"]["method"]
    visual = plan["leaders"]["image"]["method"]
    models = [
        ("Основной поиск", "nf4", main),
        ("Mistral MM 1B", "mistral", visual),
        ("Qwen3.5-2B + Giga", "nf4", plan["leaders"]["quality"]["method"]),
        ("Qwen3-VL Emb 2B", "qv", data("experiments/vision_frozen.json")["method"]),
        (
            "BM25 по надписи",
            "bm25s",
            data("experiments/frozen.json")["production"]["ocr"] + ":lemma",
        ),
    ]
    metrics = ["hit5", "mrr10", "ndcg10", "recall10", "target5"]
    raw = [
        [float(rows_test[model, method][k]) for k in metrics]
        for _, model, method in models
    ]
    body = [
        [label, *[f(v, 4) for v in obs]]
        for (label, _, _), obs in zip(models, raw, strict=True)
    ]
    best = [
        (i, j + 1)
        for i, a in enumerate(raw)
        for j, v in enumerate(a)
        if v == max(b[j] for b in raw)
    ]
    tbl(
        ["Поиск", "Hit@5", "MRR@10", "NDCG@10", "Recall@10", "Цель@5"],
        body,
        [46, 24, 25, 28, 27, 24],
        numeric=range(1, 6),
        bold=best,
        size=10,
    )
    para(
        "Hit@5 — доля запросов с подходящим ответом в пятёрке. Цель@5 требует найти исходный мем. MRR учитывает позицию первого совпадения, NDCG — порядок и степень релевантности, Recall — долю найденных подходящих мемов. Жирным отмечены лучшие значения среди показанных строк.",
        9.6,
        GREY,
        before=6,
        height=12.8,
    )
    para(
        "Разбор основного режима по каналам. NDCG@10 составил 0,609 при поиске только по распознанным надписям и 0,685 при поиске по описаниям. Совместное использование обоих источников дало 0,776.",
        10.6,
        height=14,
    )
    section("Где полезен каждый режим")
    groups = {(x["group"], x["method"]): x for x in rows(R / "test/frozen_groups.csv")}
    body = []
    for g, label in [
        ("text", "Надпись"),
        ("visual", "Сцена"),
        ("meaning", "Смысл шутки"),
        ("situation", "Ситуация"),
    ]:
        n = int(groups[g, main]["n"])
        body.append(
            [
                label,
                n,
                *[round(float(groups[g, m]["hit5"]) * n) for m in (main, visual)],
            ]
        )
    tbl(
        ["Тип запроса", "Всего", "Основной · нашли", "Mistral · нашли"],
        body,
        [53, 24, 51, 46],
        numeric=(1, 2, 3),
        size=10.3,
    )
    para(
        "Числа показывают, сколько раз нашёлся подходящий ответ в первой пятёрке. Отдельно у шести мемов без подписи Mistral сработала в 22 из 24 случаев, основной поиск — в 16. Эти запросы уже учтены в таблице.",
        9.7,
        GREY,
        before=6,
        height=13,
    )
    note(
        "По запросу «вместо сна смотрю ютуб» основной поиск вернул частично подходящий мем на третьем месте. Исходная шутка про утку в пятёрку не попала. Поэтому Hit@5 для этого запроса равен 1, а Цель@5 равна 0."
    )
    para(
        "Разница NDCG@10 между Mistral и основным режимом составила +0,0347. Парный 95%-й интервал по изображениям от −0,0138 до +0,0892 включает ноль. Для уверенного выбора на большом каталоге нужны независимые запросы и проверка людьми.",
        10.5,
        height=14,
    )


def handoff(full):
    n = data("data/full/memes.json")["status"]["kept"]
    counts = Counter(
        pq.read_table(R / "full/cyr_small/ocr.parquet", columns=["ocr_status"])[
            "ocr_status"
        ].to_pylist()
    )
    assert sum(counts.values()) == n and not counts.get("error")
    chapter(
        3,
        "Интеграция",
        "Что подключаем к приложению",
        f"Из 28 281 файла Google Drive после удаления повторов и нечитаемых файлов осталось {num(n)} изображений. OCR вернул текст для {num(counts['ok'])} мемов. Ещё в {num(counts['no_text'])} случаях он не обнаружил текста. Ошибок обработки не было.",
    )
    if full:
        audit = data("artifacts/indexes/full/audit.json")
        assert audit["vectors"]["desc"][0] == n
        visual = data("artifacts/embeddings/mistral/full/meta.json")
        assert visual["count"] == n
        note(
            f"Для {num(n)} мемов готовы текстовый и визуальный индексы. Время ответа и качество поиска оценивали на валидационном каталоге из 100 мемов. Для каталога Drive проверили покрытие и соответствие ID."
        )
    else:
        note(
            "Состояние на 17 декабря. OCR полного корпуса завершён. Генерация описаний идёт, затем будут построены индексы. Сайт пока использует 100 мемов. Оценки качества на полном каталоге ещё нет."
        )
    section("Контракт данных")
    tbl(
        ["Компонент", "Как подключить"],
        [
            [
                "Идентификаторы",
                "Связать записи по id. В data/full/sources.parquet сохранены исходные адреса и соответствия дубликатов.",
            ],
            [
                "Поисковый индекс",
                "Файл полного индекса с OCR и описаниями — data/full/indexed.parquet. В матрицах NPY порядок строк задаёт соседний ids.json.",
            ],
            [
                "Векторы текста",
                "Giga NF4 выдаёт 2 048 чисел float32. Поля с суффиксом _nf4 используются в поиске. Для стандартных полей на 1 024 значения используется BGE-M3.",
            ],
            [
                "CLIP",
                "Поле clip_embedding пока равно null. Передать отдельную матрицу и список ID. Указать версию модели, размерность и способ нормализации.",
            ],
        ],
        [45, 129],
        size=10.2,
        height=13.5,
    )
    section("Как проверить API на машине с индексом")
    para(
        "GET /api/info показывает каталог, число мемов и доступные режимы. В режиме auto используется смесь OCR и описаний, в mistral — прямое сравнение с картинкой. После смены модели первый запрос занимает дольше.",
        10.6,
        height=14,
    )
    para(
        "GET /api/search?q=кот&mode=auto&k=5",
        11,
        ACCENT,
        True,
        after=5,
        face="Courier New",
    )
    para(
        "Ответ содержит время ms и список items. Поле image ведёт к /image/{id}. Локальный адрес сервера и инструкция запуска находятся в README.md. Для замера скорости запросы стоит группировать по режимам.",
        10.5,
        height=14,
    )
    section("Перед демонстрацией и конкурсом")
    para(
        "Валидация. Собрать независимые запросы к русской и английской частям Drive. Объединить первые десять результатов каждого метода, включая CLIP. Двум участникам независимо оценить ответы по шкале 0–2, скрыв названия методов.",
        10.6,
        height=14,
    )
    para(
        "Качество. Эталоны и оценки релевантности подготовлены ИИ по просмотренным изображениям. На 40 мемах test ошибки OCR составили 10,5% по символам и 15,6% по словам. На 15 мемах dev каждая из трёх VLM полностью объяснила только три шутки. Подписи и метки безопасности требуют проверки.",
        10.6,
        height=14,
    )
    para(
        "Права. Для foldl указана CC BY-SA 4.0. Условия распространения yaneivan и архива Drive не подтверждены. До публичного показа проверить иллюстрации и авторство.",
        10,
        GREY,
        height=13,
    )
    para(
        "Данные для сверки в проекте  ·  experiments/protocol.md  ·  results/{dev,test}/all_procedures.csv",
        9,
        GREY,
        before=2,
        height=12,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    start()
    plan = production_plan()
    decision(plan, rows(R / "dev/all_procedures.csv"))
    evaluation(plan)
    handoff("--full" in sys.argv)
    with tempfile.TemporaryDirectory() as d:
        wd = Path(d)
        path = wd / (TITLE + ".docx")
        doc.save(path)
        subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation={(wd / 'profile').as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(wd),
                str(path),
            ],
            check=True,
        )
        pdf = path.with_suffix(".pdf")
        summary = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
        print(summary)
        assert (
            int(
                next(v for v in summary.splitlines() if v.startswith("Pages:")).split()[
                    -1
                ]
            )
            == 3
        )
        for out in (path, pdf):
            (OUT / out.name).write_bytes(out.read_bytes())
