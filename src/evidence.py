"""Public scores and publication dates. No local retrieval metrics here."""

from collections import defaultdict
from pathlib import Path

E = Path("experiments/evidence")
models = {
    "bge": "BAAI/bge-m3",
    "arctic": "Snowflake/snowflake-arctic-embed-l-v2.0",
    "e5": "intfloat/multilingual-e5-small",
    "giga": "ai-sage/Giga-Embeddings-instruct-480M-0826",
    "mini": "sergeyzh/rubert-mini-frida",
    "kasya": "Quakeer444/Kasya-embed-150M",
}
names = dict(
    zip(
        models.values(),
        [
            "BGE-M3",
            "Arctic L v2",
            "E5-small",
            "Giga 480M",
            "RuBERT Mini FRIDA",
            "Kasya 150M",
        ],
    )
)
models["qv"] = "Qwen/Qwen3-VL-Embedding-2B"
models["kasya16"] = models["kasya"]
models["nf4"] = "ai-sage/Giga-Embeddings-instruct"
names.update(
    {
        "ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826": "Giga MoE 10B",
        "ai-sage/Giga-Embeddings-instruct": "Giga 3,45B",
        "ai-sage/Giga-Embeddings-instruct-3B-0826": "Giga 3B",
        "sshalimov04/ru-reranker-edge-150m": "Edge 150M",
        "mistralai/Mistral-Multimodal-Embed-1B": "Mistral MM Embed 1B",
        "dnotitia/DNA-VL-STEER-2B": "DNA-VL-STEER 2B",
        "royokong/e5-v": "E5-V",
    }
)


def hyperlink(r, y, label, url):
    r.text(43, y, label, 10.6, "M", r.teal)
    r.c.linkURL(url, (43, r.H - y - 3, 550, r.H - y + 12), relative=0)


def mteb(r):
    r.start("Внешняя оценка   /   Проверено 17.12.2026", "Когда появились оценки MTEB")
    y = r.paragraph(
        134,
        "Снимок mteb/results загружен 17 декабря в 14:01 UTC и содержит 8 992 650 строк. Даты измерения в нём нет. Поэтому для ключевых моделей дополнительно проверены история файлов и совпадение оценки с исходным JSON для конкретной ревизии весов.",
    )
    dates = defaultdict(list)
    if (E / "mteb_history.csv").exists():
        for rec in r.read(E / "mteb_history.csv"):
            if rec["verified"] == "True":
                dates[rec["model"], rec["task"]].append(rec["date"])

    def date(model, task):
        d = dates.get((model, task))
        if not d:
            return "—"
        return ".".join(d[0][2:].split("-")[::-1])

    y = r.title(y + 18, "Русскоязычный поиск  ·  113 полных результатов")
    rows = r.read(E / "mteb_retrieval.csv")
    sel = [
        (i, x) for i, x in enumerate(rows, 1) if i <= 3 or x["model"] in models.values()
    ]
    body = []
    for i, x in sel:
        n = x["model"]
        body.append(
            [
                names[n] + (" *" if x["trained_on"] else ""),
                str(i),
                *[r.f(x[k]) for k in ["RuBQ", "MIRACL", "RIA", "macro"]],
                date(n, "RuBQRetrieval"),
            ]
        )
    y = r.table(
        y,
        ["Модель", "Место", "RuBQ", "MIRACL", "РИА", "Среднее", "Дата RuBQ"],
        body,
        [43, 221, 273, 334, 390, 460, 552],
        higher=range(2, 6),
        step=19,
        size=9.6,
    )
    y = r.paragraph(
        y,
        "В таблице среднее NDCG@10 по трём задачам MTEB. Для RuBQ взят test. Для MIRACL и РИА использованы версии HardNegatives.v2 на dev и test соответственно. Для каждой модели совпадают ревизии всех трёх строк. Звёздочка означает, что MTEB пометил использование хотя бы одной задачи в обучении.",
        10.6,
    )
    y = r.title(y + 18, "Последнее изменение каждого файла с результатом")
    body = [
        [
            names[x["model"]],
            x["revision"][:8],
            *[
                date(x["model"], task)
                for task in (
                    "RuBQRetrieval",
                    "MIRACLRetrievalHardNegatives.v2",
                    "RiaNewsRetrievalHardNegatives.v2",
                )
            ],
        ]
        for i, x in sel
    ]
    y = r.table(
        y,
        ["Модель", "Ревизия", "RuBQ", "MIRACL", "РИА"],
        body,
        [43, 263, 358, 456, 552],
        step=16.5,
        size=9.3,
    )
    y = r.paragraph(
        y,
        "Даты в UTC ограничены временем снимка. Изменение файла могло затронуть метаданные. Прочерк означает отсутствие подтверждённой даты. Файлы с численными результатами и хешами находятся в experiments/evidence.",
        10.3,
        color=r.dim,
    )
    hyperlink(
        r,
        y + 9,
        "Снимок MTEB на Hugging Face",
        "https://huggingface.co/datasets/mteb/results/tree/26940fe37a6d1cb611fa8e850499122cb80a2b52",
    )
    r.start("Внешняя оценка   /   Поисковые задачи", "Ранжирование и поиск по картинке")
    y = r.paragraph(
        134,
        "По исходным файлам подтверждены 37 из 37 проверенных значений. В задачах перестановки RuBQ использует MAP, MIRACL — NDCG@10. Среднее этих баллов служит ориентиром. В задачах поиска изображений обе оценки измеряют NDCG@10.",
    )
    y = r.title(y + 17, "Перестановка кандидатов  ·  152 полных результата")
    ranks = r.read(E / "mteb_rerank.csv")
    body = [
        [
            names.get(x["model"], x["model"].split("/")[-1]),
            *[r.f(x[k]) for k in ("RuBQ", "MIRACL", "macro")],
            x["trained_on"] or "—",
        ]
        for x in ranks[:5]
    ]
    y = r.table(
        y,
        ["Модель", "RuBQ", "MIRACL", "Среднее", "В обучении"],
        body,
        [43, 250, 337, 436, 552],
        step=21,
        higher=range(1, 4),
    )
    y = r.paragraph(
        y,
        "Edge 150M занял четвёртое место. Для него MIRACL отмечен как использованный при обучении. Внешняя строка относится к ревизии d3f4bbf8. На ноутбуке проверена более поздняя сборка aa7d0033 с весами INT8. Совпадение баллов между версиями не предполагается.",
        10.6,
    )
    y = r.title(y + 18, "Русский запрос → изображение  ·  44 результата")
    panel = r.read(E / "mteb_visual.csv")
    body = [
        [
            names[x["model"]],
            *[r.f(x[k]) for k in ("XM3600", "XFlickr", "macro")],
            date(x["model"], "XM3600T2IRetrieval"),
        ]
        for x in panel[:3]
    ]
    y = r.table(
        y,
        ["Модель", "XM3600", "XFlickr", "Среднее", "Дата XM3600"],
        body,
        [43, 266, 344, 431, 552],
        higher=range(1, 4),
        step=21,
    )
    y = r.paragraph(
        y,
        "Показаны XM3600T2IRetrieval и XFlickr30kCoT2IRetrieval, часть test, поднабор ru. Это ориентир для отдельного модуля визуального поиска команды. В Memdex доступны поиск по описаниям и два прямых визуальных режима. Поле clip_embedding оставлено для команды.",
        10.6,
    )
    y = r.title(y + 18, "Почему рейтинги расходятся")
    y = r.paragraph(
        y,
        "На трёх задачах поиска из MTEB Kasya опережает Giga 480M. На 23 общих задачах rusBEIR-lite выше Giga 480M. У рейтингов различаются документы, состав задач и условия обучения. Поэтому обе модели включены в проверку на Memdex.",
    )
    hyperlink(
        r,
        y + 12,
        "История исходных результатов MTEB",
        "https://github.com/embeddings-benchmark/results",
    )
    r.paragraph(
        y + 37,
        "Полные срезы находятся в mteb_retrieval.csv, mteb_rerank.csv и mteb_visual.csv. Для истории изменений используется mteb_history.csv. Макросредние пересчитаны по указанным задачам и не являются общим рейтингом MTEB.",
        10.2,
        color=r.dim,
    )


def ocr(r):
    r.start("Внешняя оценка   /   OCR", "Кириллица и сложные снимки")
    data = r.js("experiments/ocr/fresh/evidence.json")
    y = r.paragraph(
        134,
        "В RU OCR Benchmark Hard 29 документов по пять вариантов и 3 182 фрагмента с известным положением. Последнее изменение таблицы 13 декабря добавило Small. У шести других систем результаты совпадают с таблицей 8 декабря. Изображения набора были опубликованы 19 ноября.",
    )
    y = r.title(y + 16, "RU OCR Benchmark Hard  ·  13 декабря 2026")
    hard = data["ru_hard"]
    pages = {x["model"]: x for x in hard["pages"]}
    low = {x["model"]: x for x in hard["categories"]["Low quality (29 pages)"]}
    rows = []
    for x in hard["crops"]:
        n = x["model"]
        rows.append(
            [
                n.replace("PP-OCR", ""),
                *[
                    r.f(k, 2) + "%"
                    for k in [pages[n]["wer_pct"], low[n]["wer_pct"], x["wer_pct"]]
                ],
                r.f(x["one_minus_ned"]),
                r.f(x["accuracy_pct"], 2) + "%",
            ]
        )
    y = r.table(
        y + 2,
        ["Модель", "Страница", "Низкое кач.", "Фрагмент", "1−NED", "Точно"],
        rows,
        [43, 230, 320, 407, 472, 552],
        lower=[1, 2, 3],
        higher=[4, 5],
        step=21,
        size=9.4,
    )
    y = r.paragraph(
        y,
        "Первые три числовых столбца показывают WER. Последние два отражают сходство строк и долю точных ответов на фрагментах. Для страниц применялись разные детекторы. Таблицу составил поставщик весов. Ниже приведена независимая проверка на другом материале.",
        10.7,
    )
    y = r.title(y + 15, "FineBooks BHL OCR  ·  выпуск 15 декабря")
    rows = [
        [
            rec["name"],
            *[
                r.f(rec[k], 4)
                for k in ("cer_all", "content_cer", "sparse_cer", "recall")
            ],
        ]
        for rec in data["bhl"]["data"][:4]
    ]
    y = r.table(
        y,
        ["Система", "CER всего", "С текстом", "Мало текста", "Recall слов"],
        rows,
        [43, 268, 355, 454, 552],
        lower=[1, 2, 3],
        higher=[4],
        step=19,
        size=9.4,
    )
    y = r.paragraph(
        y,
        "Среди 2 165 страниц старых книг на четырёх языках 428 почти пустых. Ошибочные вставки могут поднять CER выше единицы. В декабрьском обновлении сохранились без изменений 28 из 32 прежних строк. Свежая дата выпуска не гарантирует новых замеров лидеров.",
        10.5,
    )
    y = r.paragraph(
        y + 7,
        "Для мемов вывод практический. Нужно отдельно проверять пропуски блоков, ложный текст на визуальных шутках и цену обработки. У английских и русских документов нет гарантированного сходства с этим набором.",
        10.5,
    )
    hyperlink(
        r, y + 9, "Metrika Labs · результаты 13 декабря", data["sources"]["ru"]["url"]
    )
    hyperlink(
        r, y + 30, "FineBooks · версия board-2026-12-15", data["sources"]["bhl"]["url"]
    )
