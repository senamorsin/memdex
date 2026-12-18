"""Comparable leaderboards, reported separately from local retrieval trials."""


def add_pages(r, dev, model, key, vlm, weight):
    def group(
        page, head, body, cols, selected=(), step=19, higher=range(1, 6), lower=(6,)
    ):
        return r.table(
            page,
            head,
            body,
            cols,
            selected=selected,
            step=step,
            size=9.4,
            higher=higher,
            lower=lower,
        )

    r.start("Внешняя оценка   /   Текстовые модели", "Лидеры поиска на русском языке")
    y = r.paragraph(
        134,
        "Срез Hugging Face rusBEIR-lite от 11 декабря 2026 года включает 49 записей. Ранние результаты получены на 29 или 27 задачах, свежие на 23. Ниже метрики заново усреднены только по 23 общим задачам. В каждой строке указана дата из results.jsonl.",
    )
    rank = r.read("experiments/evidence/rusbeir23.csv")
    names = {
        "ai-sage/Giga-Embeddings-instruct": "Giga instruct 3,45B",
        "ai-sage/Giga-Embeddings-instruct-3B-0826": "Giga 3B 0826",
        "ai-sage/Giga-Retrieval-instruct": "Giga Retrieval",
        "ai-sage/Giga-Embeddings-instruct-480M-0826": "Giga 480M 0826",
        "Snowflake/snowflake-arctic-embed-l-v2.0": "Arctic L v2.0",
        "ai-forever/FRIDA": "FRIDA",
        "google/embeddinggemma-300m": "EmbeddingGemma",
        "BAAI/bge-m3": "BGE-M3",
        "IIIaHTu/komaru_embeddings": "Komaru",
        "Quakeer444/Kasya-embed-150M": "Kasya 150M",
        "sergeyzh/rubert-mini-frida": "RuBERT Mini FRIDA",
        "intfloat/multilingual-e5-small": "E5-small",
        "bm25": "BM25",
        "IIIaHTu/komugi_embeddings": "Komugi",
    }
    body = [
        [
            names[x["model_id"]],
            ".".join(x["date"][2:].split("-")[::-1]),
            *[r.f(x[k]) for k in ["NDCG@10", "MRR@10", "MAP@10", "Recall@10", "P@1"]],
        ]
        for x in rank
        if x["model_id"] in names
    ]
    y = group(
        y + 12,
        ["Модель", "Дата", "NDCG@10", "MRR@10", "MAP@10", "R@10", "P@1"],
        body,
        [43, 234, 307, 374, 438, 497, 552],
        step=18.5,
        higher=range(2, 7),
        lower=(),
    )
    y = r.title(y + 7, "Как отбирали кандидатов для ноутбука")
    y = r.paragraph(
        y,
        "Giga 480M — самая сильная из показанных компактных моделей по NDCG. У двух лидеров около 3 млрд параметров. Их веса в 16 битах занимают свыше 6 ГБ до выделения памяти под вычисления. Для 8 ГБ предпочтительнее компактный вариант. Kasya добавлена 11 декабря, Komaru и Komugi — 10 декабря. Более свежая запись сама по себе не означает лучший результат.",
        10.8,
    )
    y = r.paragraph(
        y + 8,
        "В итоговый балл не входят шесть дорогих задач, включая rus-miracl и rus-mmarco. Ни один результат из этой таблицы не описывает качество поиска по мемам. Для квантизованных весов нужны отдельные прогоны.",
        10.8,
    )
    r.text(
        43,
        y + 13,
        "Открыть исходный набор результатов на Hugging Face",
        10.6,
        "M",
        r.teal,
    )
    r.c.linkURL(
        "https://huggingface.co/spaces/sergeyzh/rusBEIR-lite/blob/a8fb7255285e52ef1eefbecd0399cb4a1517db2e/results.jsonl",
        (43, r.H - y - 17, 490, r.H - y + 2),
        relative=0,
    )
    r.paragraph(
        y + 36,
        "Воспроизводимый расчёт и все 49 записей находятся в experiments/evidence/leaderboard.py и rusbeir23.csv. Дата записи обозначает дату, указанную автором. Она не доказывает момент завершения обучения модели.",
        9.8,
        color=r.dim,
    )
    r.start("Сравнение   /   240 запросов dev", "Смена кодировщика и описания")
    y = r.paragraph(
        134,
        "Первые строки сравнивают только поиск по распознанному тексту. Затем при неизменном OCR 512 к нему добавлено описание. Вес надписи в смешанном поиске зафиксирован на 40% для сопоставимости. Время p95 включает кодирование запроса и поиск, без HTTP.",
    )
    ocr = "v5_mobile_original_512_cpu"
    encs = [m for m in r.MODELS if any(a["model"] == m for a in dev)]

    def find(m, name):
        return next((a for a in dev if a["model"] == m and a["method"] == name), None)

    def row(name, record):
        return (
            [name]
            + [r.f(record[t]) for t in ("hit5", "mrr10", "ndcg10", "recall10", "map10")]
            + [r.f(record["p95_ms"], 1)]
        )

    header = ["Конфигурация", "Hit@5", "MRR@10", "NDCG@10", "R@10", "MAP@10", "p95, мс"]
    cols = [43, 224, 288, 359, 418, 487, 552]
    y = r.title(y + 12, "Векторы надписей  ·  один OCR")
    body = [row(r.MODELS[m], find(m, ocr + ":dense")) for m in encs]
    y = group(y, header, body, cols, step=17)
    y = r.title(y + 5, "Один VLM  ·  Qwen3-VL-4B, 416 пикселей")
    body = [row(r.MODELS[m], find(m, "qwen3vl4_q4_balanced:mix40:dense")) for m in encs]
    y = group(y, header, body, cols, step=17)
    r.paragraph(
        y,
        "MAP@10 усредняет точность в позициях релевантных ответов. Знаменатель равен минимуму из 10 и числа положительных оценок. В CSV также указаны Hit@1, Цель@5, Цель@10, MRR исходника и p50. У разных вариантов BGE отличаются устройство и точность вычислений.",
        10.4,
        color=r.dim,
    )
    r.start("Сравнение   /   Описания", "Генерация и поиск по описаниям")
    y = r.paragraph(
        134,
        "Cyr обозначает v6 Small Cyrillic, Cyr M — Medium. Числа 512 и 960 относятся к ограничению размера для базового OCR. Вариант «фото» генерирует описание без OCR. В таблице поиска ко всем описаниям добавлено 40% сходства с надписью.",
    )
    y = r.title(y + 15, "Один кодировщик  ·  " + r.MODELS[model])
    body = [
        row(label, find(model, k + ":mix40:dense"))
        for k, label in r.VLMS.items()
        if find(model, k + ":mix40:dense")
    ]
    y = group(
        y,
        header,
        body,
        cols,
        step=17,
        selected=[i for i, x in enumerate(body) if x[0] == r.VLMS[vlm]],
    )
    y = r.title(y + 5, "Стоимость генерации  ·  100 изображений")
    rows = []
    for k, label in r.VLMS.items():
        if not find(model, k + ":mix40:dense"):
            continue
        cfg = r.js("results/vlm/" + k + ".config.json")
        st = r.js("results/vlm/" + k + ".stats.json")
        rows.append(
            [
                label,
                str(st["ok"]),
                str(st["retries"]),
                str(cfg["max_side"]),
                str(cfg["parallel"]),
                r.f(st["amortized_ms"], 0),
                r.f(st["p95_latency_ms"] / 1000, 1),
            ]
        )
    y = group(
        y,
        ["Вариант Q4", "JSON", "Повторы", "px", "Потоки", "мс/кадр", "p95, с"],
        rows,
        [43, 201, 270, 321, 389, 477, 552],
        higher=[1],
        lower=[2, 5, 6],
        selected=[i for i, x in enumerate(rows) if x[0] == r.VLMS[vlm]],
        step=16.5,
    )
    r.paragraph(
        y,
        "Стоимость кадра равна длительности пакета, делённой на число изображений. P95 показывает время ожидания отдельного ответа при указанном параллелизме. В оба времени генерации не включён OCR. JSON показывает число валидных ответов после повторов.",
        10.4,
        color=r.dim,
    )
    r.start("Сравнение   /   Распознавание", "Влияние OCR на выдачу")
    y = r.paragraph(
        134,
        "Каждый детектор и распознаватель проверен на одинаковых изображениях. В правых столбцах показан поиск по надписи без VLM. Качество распознавания измерено по 60 изображениям dev, качество поиска — по 240 запросам к общему каталогу. Лучшая транскрипция не обязана давать лучший поиск.",
    )
    box = {x["variant"]: x for x in r.read("results/ocr/boxes_dev.csv")}
    data = []
    for o in r.read("results/ocr/dev.csv"):
        variant = o["variant"]
        rec = find(model, variant + ":dense")
        if rec is None or variant not in box:
            continue
        label = (
            variant.replace("_original", "")
            .replace("mobile", "mob")
            .replace("medium", "med")
            .replace("dynamic", "dyn")
            .replace("small", "sm")
            .replace("int8", "i8")
            .replace("_cpu", "")
            .replace("contrast", "CLAHE")
            .replace("upscale", "×1,5")
            .replace("sharpen", "резк.")
            .replace("_", " ")
        )
        data.append(
            [
                label,
                r.pc(o["cer"]),
                r.pc(o["wer"]),
                r.pc(box[variant]["missed_rate"]),
                r.f(o["mean_ms"], 0),
                r.f(rec["hit5"]),
                r.f(rec["ndcg10"]),
            ]
        )
    y = group(
        y + 7,
        ["OCR", "CER", "WER", "Пропуск", "мс", "Hit@5", "NDCG@10"],
        data,
        [43, 219, 274, 344, 396, 462, 552],
        [
            i
            for i, a in enumerate(data)
            if a[0]
            == (
                "v5 mob cyr sm 512"
                if "cyr_small" in vlm
                else "v5 mob cyr med 512"
                if "cyr_medium" in vlm
                else "v5 mob 512"
            )
        ],
        higher=[5, 6],
        lower=range(1, 5),
        step=16.5,
    )
    r.paragraph(
        y,
        "Все варианты Paddle используют CPU. sm означает Small, med — Medium, Cyr — распознаватель Metrika Labs. В колонке времени приведена средняя длительность OCR на кадр в первом прогоне. Числа учитывают разную фоновую нагрузку. Обозначение пропуска относится к геометрии текстовых областей. Для выдачи используется "
        + r.MODELS[model]
        + ".",
        10.3,
        color=r.dim,
    )


def external(r):
    from collections import defaultdict

    boards = defaultdict(lambda: defaultdict(dict))
    for row in r.read("experiments/vlm_fresh.csv"):
        rec = boards[row["benchmark"]][row["model"]]
        rec[row["metric"]] = float(row["value"])
        rec["date"] = ".".join(row["date"][2:].split("-")[::-1])
    r.start("Внешняя оценка   /   Проверено 17.12.2026", "Сцена, юмор и чтение текста")
    y = r.paragraph(
        134,
        "Актуальность проверялась по дате результата, версии таблицы и истории изменений. Эти даты могут расходиться. Внешние рейтинги помогают определить кандидатов. Они не измеряют качество поиска Memdex.",
        11.3,
    )
    y = r.title(y + 16, "MERA Multimodal  ·  задания на русском языке")
    board = boards["MERA Multimodal"]
    names = [
        "GigaChat3.5-Omni-432B-A28B",
        "Qwen3.6-27B",
        "Gemma-4-E4B-it",
        "Gemma-4-E2B-it",
        "Qwen3-VL-4B-Instruct",
    ]
    y = r.table(
        y,
        ["Модель", "Посылка", "Image", "ruTiE", "ruCommonVQA", "WEIRD"],
        [
            [
                name,
                board[name]["date"],
                *[
                    r.f(board[name][k])
                    for k in ["score_image", "ruTiE_Image", "ruCommonVQA", "WEIRD"]
                ],
            ]
            for name in names
        ],
        [43, 271, 333, 390, 492, 552],
        higher=range(2, 6),
        step=18,
        size=9.3,
    )
    y = r.paragraph(
        y,
        "ruTiE-Image включает иронию и мемы наряду с другими задачами. У лидеров сотни или десятки миллиардов параметров. У Gemma 4 E2B пакет Q4 с проектором занимает около 4 ГБ. Размер активной части отличается от общего числа параметров.",
        10.4,
    )
    y = r.title(y + 13, "MDPBench  ·  обновление данных 17 декабря")
    board = boards["MDPBench"]
    names = sorted(board, key=lambda n: -board[n]["overall"])[:4]
    y = r.table(
        y,
        ["Модель", "Общий", "Русский", "Фото", "Цифровые", "Латиница"],
        [
            [
                name,
                *[
                    r.f(board[name][k], 1)
                    for k in ["overall", "RU", "photo", "digital", "latin"]
                ],
            ]
            for name in names
        ],
        [43, 236, 305, 375, 465, 552],
        higher=range(1, 6),
        step=18,
        size=9.4,
    )
    y = r.paragraph(
        y,
        "Первая позиция в среднем и лидер по русскому различаются. Это разбор документов. По таким оценкам нельзя судить о наличии подходящих координат и CER на мемах.",
        10.4,
    )
    y = r.title(y + 12, "Arena Vision  ·  строки от 25 ноября")
    rows = []
    for group, label in [("captioning", "Подписи"), ("humor", "Юмор"), ("ocr", "OCR")]:
        name, rec = max(
            boards["Arena Vision " + group].items(), key=lambda z: z[1]["rating"]
        )
        rows.append(
            [
                label,
                name,
                r.f(rec["rating"], 1),
                r.f(rec["rating_lower"], 1) + " – " + r.f(rec["rating_upper"], 1),
                r.num(rec["vote_count"]),
            ]
        )
    y = r.table(
        y,
        ["Раздел", "Лидер", "Рейтинг", "Интервал", "Голоса"],
        rows,
        [43, 285, 358, 478, 552],
        step=18,
        size=9.4,
    )
    r.paragraph(
        y,
        "Файлы Arena обновлены 17 декабря, сами строки старше. Это оценки предпочтений. Облачным моделям изображения не отправлялись. История версий и ссылки сохранены в experiments/vlm_sources.json.",
        10.1,
        color=r.dim,
    )
    r.start(
        "Внешняя оценка   /   Локальные кандидаты", "Что проверять на видеокарте 8 ГБ"
    )
    y = r.paragraph(
        134,
        "Таблица LiquidAI опубликована 3 ноября 2026 года. Для компактных моделей смотрим не только на чтение текста, но и на ответы о сцене, ошибки восприятия и многоязычность. Данные производителя относятся к разным режимам рассуждения, локальную квантизацию они не проверяют.",
    )
    board = boards["LiquidAI 62 benchmarks"]
    names = [
        "LFM3-VL-2B",
        "LFM3-VL-2B (no think)",
        "LFM2.5-VL-3B",
        "MiniCPM-V 4.7 1B",
        "Qwen3.5-2B",
        "Qwen3.5-4B",
        "Gemma 4 E2B",
    ]
    y = r.table(
        y + 8,
        ["Модель", "TextVQA", "OCR v1", "Hallusion", "RealWorldQA", "MMBench¹"],
        [
            [
                n,
                *[
                    r.f(board[n][k], 1) if k in board[n] else "—"
                    for k in [
                        "TextVQA (val)",
                        "OCRBench v1",
                        "HallusionBench",
                        "RealWorldQA",
                        "Multilingual MMBench",
                    ]
                ],
            ]
            for n in names
        ],
        [43, 222, 286, 356, 459, 552],
        higher=range(1, 6),
        step=19,
        size=9.4,
    )
    y = r.paragraph(
        y,
        "¹ Multilingual MMBench. Показаны баллы авторов. Рост HallusionBench означает лучшее качество. Вариант no think выделен отдельно, поскольку скорость массовой генерации важна не меньше, чем стоимость загрузки весов.",
        10.5,
    )
    y = r.title(y + 18, "Проверка второго этапа поиска")
    y = r.paragraph(
        y,
        "Полный rusBEIR на 29 задачах. Даты строк указаны отдельно. В августе улучшение качества у Arctic после перестановки первых 20 ответов уже заметно с Qwen 0.6B. Признак verified в полном рейтинге выключен. Перенос выигрыша на мемы требует своего прогона.",
        10.7,
    )
    src = [x for x in r.read("experiments/rerank_fresh.csv") if x["board"] == "rusBEIR"]
    selected = []
    for x in src:
        name = x["model"].replace("__", "/")
        if not (name.startswith("Snowflake/") or name.startswith("BAAI/bge-m3")):
            continue
        model = "Arctic" if name.startswith("Snowflake/") else "BGE-M3"
        if "+" in name:
            model += " + " + name.split("/")[-1].replace(
                "Qwen3-Reranker-", "Qwen "
            ).replace("bge-reranker-v2-m3", "BGE v2")
        selected.append(
            [
                model,
                ".".join(x["row_date"][2:].split("-")[::-1]),
                *[r.f(x[k]) for k in ["NDCG@10", "MRR@10", "Recall@10", "MAP@10"]],
            ]
        )
    y = r.table(
        y + 5,
        ["Пара", "Дата", "NDCG@10", "MRR@10", "R@10", "MAP@10"],
        selected,
        [43, 250, 334, 414, 476, 552],
        higher=range(2, 6),
        step=18,
        size=9.5,
    )
    r.paragraph(
        y,
        "Для локального сравнения выбран ru-reranker-edge-150m. Его карточка от 10 ноября содержит результаты на русском и доступный ONNX INT8. Метрики карточки не приписываются квантизованным весам. Данные и ссылки находятся в experiments/rerank_fresh.md.",
        10.4,
        color=r.dim,
    )
