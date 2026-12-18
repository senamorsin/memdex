"""Held-out comparisons, uncertainty, representative misses and operations."""

from pathlib import Path

from reportlab.lib.colors import HexColor


def final_pages(r, model, key, vlm, test, dev):
    cfg = r.js("experiments/frozen.json")["production"]
    ocr = cfg["ocr"]

    def fetch(encoder, method, rows=test):
        return next(a for a in rows if a["model"] == encoder and a["method"] == method)

    encs = [m for m in r.MODELS if any(a["model"] == m for a in test)]
    r.start("Отложенная проверка   /   160 запросов", "Проверка всех моделей на test")
    y = r.paragraph(
        134,
        "Выбор сделан по dev до расчёта этой таблицы. Сверху меняется только кодировщик. Снизу меняются входные данные и генератор описания. Доля надписи во всех строках соответствует зафиксированной смеси.",
    )
    y = r.title(y + 13, "Одинаковые описания  ·  " + r.VLMS[vlm])

    def table(y, rows, idx):
        content = [
            [
                label,
                *[r.f(a[k]) for k in ("hit5", "mrr10", "ndcg10", "recall10", "map10")],
                r.f(a["p95_ms"], 1),
            ]
            for label, a in rows
        ]
        return r.table(
            y,
            ["Вариант", "Hit@5", "MRR@10", "NDCG@10", "R@10", "MAP@10", "p95, мс"],
            content,
            [43, 212, 275, 347, 410, 486, 552],
            step=18.5,
            size=9.6,
            selected=[idx],
            higher=range(1, 6),
            lower=[6],
        )

    y = table(y, [(r.MODELS[m], fetch(m, key)) for m in encs], encs.index(model))
    y = r.title(y + 9, "Одинаковые эмбеддинги  ·  " + r.MODELS[model])
    vlms = [v for v in r.VLMS if any(x["method"] == v + ":dense" for x in test)]
    y = table(
        y,
        [(r.VLMS[v], fetch(model, v + ":" + cfg["method"] + ":dense")) for v in vlms],
        vlms.index(vlm),
    )
    r.paragraph(
        y,
        "Синяя отметка указывает на основной вариант. Порядок близких строк может меняться на другой выборке. Все измерения сохранены в results/test/comparison.csv.",
        10.6,
        color=r.dim,
    )
    r.start(
        "Отложенная проверка   /   Неопределённость", "Насколько устойчив результат"
    )
    y = r.paragraph(
        134,
        "У каждого мема четыре запроса. Для доверительных интервалов 10 000 раз выбирали 40 изображений с возвращением и заново усредняли их результаты. Одни и те же наборы изображений использованы для всех методов. Показаны квантили 2,5% и 97,5%.",
    )
    intervals = {
        (x["model"], x["method"], x["metric"]): x
        for x in r.read("results/test/intervals.csv")
    }
    y = r.title(y + 16, "Выбранная система  ·  95%-е интервалы")
    left, right = 227, 468
    for v in [0, 0.25, 0.5, 0.75, 1]:
        r.text(left + (right - left) * v - 7, y, r.f(v, 2), 9, "U", r.dim)
    y += 23
    for metric, label in [
        ("hit1", "HitRate@1"),
        ("hit5", "HitRate@5"),
        ("mrr10", "MRR@10"),
        ("ndcg10", "NDCG@10"),
        ("recall10", "Recall@10"),
        ("map10", "MAP@10"),
        ("target5", "Исходный мем @5"),
        ("target10", "Исходный мем @10"),
        ("target_mrr", "MRR@10 исходника"),
    ]:
        row = intervals[model, key, metric]
        a, b, v = [float(row[k]) for k in ("lo", "hi", "mean")]
        r.text(43, y, label, 10.4)
        r.rule(y - 3, left, right)
        r.rule(y - 3, left + (right - left) * a, left + (right - left) * b, r.teal, 2.4)
        r.c.setFillColor(HexColor(r.teal))
        r.c.circle(left + (right - left) * v, r.H - y + 3, 4, fill=1, stroke=0)
        r.text(552, y, r.f(v), 10.5, "M", r.teal, True)
        y += 22
    y = r.title(y + 13, "NDCG@10 относительно выбранной системы")
    body = []
    for label, method in [
        ("BM25 · леммы", ocr + ":lemma"),
        ("Векторы OCR", ocr + ":dense"),
        ("Векторы описаний", vlm + ":dense"),
        ("RRF · 4 канала", vlm + ":all"),
        ("Смесь + Edge", key + ":edge"),
    ]:
        m = intervals[model, method, "ndcg10"]
        body.append(
            [
                label,
                *[
                    r.f(m[k], 4)
                    for k in ("mean", "minus_selected", "delta_lo", "delta_hi")
                ],
            ]
        )
    y = r.table(
        y,
        ["Поиск", "NDCG@10", "Разница", "Нижняя", "Верхняя"],
        body,
        [43, 273, 363, 455, 552],
        step=20,
    )
    y = r.paragraph(
        y,
        "Положительная разница означает преимущество указанного варианта. Если интервал содержит ноль, данные не позволяют уверенно назвать один вариант лучше. Интервалы показывают неопределённость внутри этой выборки, без поправки на многократные сравнения.",
        10.7,
    )
    r.paragraph(
        y + 7,
        "Для всех моделей, комбинаций и девяти показателей интервалы находятся в results/test/intervals.csv. Есть две разные задачи оценки — найти любой подходящий ответ и найти именно оригинал.",
        10.3,
        color=r.dim,
    )
    reranking(r)
    misses(r, model, key)
    if r.validation:
        validation_index(r, model, vlm)
    else:
        operations(r, model, vlm, ocr)
    api_pages(r)


def reranking(r):
    r.start("Ранжирование   /   INT8", "Стоит ли переставлять результаты")
    y = r.paragraph(
        134,
        "После смешанного поиска ru-reranker-edge-150m читает запрос и каждый из первых кандидатов совместно. Текст кандидата составлен из надписи и описания. Ограничение 128 токенов на пару. Модель ONNX работает на четырёх потоках CPU.",
    )
    cfg = r.js("experiments/rerank_frozen.json")

    def grid(y, split):
        rows = r.read("results/rerank/winner/" + split + ".csv")
        body = []
        idx = []
        for i, x in enumerate(rows):
            top = int(x["top_k"])
            name = (
                "Без Edge" if not top else str(top) + " ответов · " + r.pc(x["alpha"])
            )
            body.append(
                [
                    name,
                    *[
                        r.f(x[k])
                        for k in ("hit5", "mrr10", "ndcg10", "recall10", "target5")
                    ],
                    r.f(x["p95_ms"], 1),
                ]
            )
            if top == cfg["top_k"] and float(x["alpha"]) == cfg["alpha"]:
                idx.append(i)
        return r.table(
            y,
            [
                "Кандидаты · вес",
                "Hit@5",
                "MRR@10",
                "NDCG@10",
                "R@10",
                "Цель@5",
                "p95, мс",
            ],
            body,
            [43, 210, 282, 353, 412, 481, 552],
            step=21,
            selected=idx,
            higher=range(1, 6),
            lower=[6],
        )

    y = r.title(y + 16, "Выбор глубины и доли Edge  ·  dev")
    y = grid(y, "dev")
    y = r.paragraph(
        y,
        "Внутри одного списка оценки каждого метода центрированы и разделены на стандартное отклонение. Доля 100% оставляет только порядок Edge. Синяя отметка показывает лучший из шести вариантов с Edge по среднему четырёх метрик на dev.",
        10.6,
    )
    y = r.title(y + 17, "Зафиксированный вариант  ·  test")
    y = grid(y, "test")
    before, after = r.read("results/rerank/winner/test.csv")
    delta = float(after["ndcg10"]) - float(before["ndcg10"])
    diff = float(after["p95_ms"]) - float(before["p95_ms"])
    y = r.paragraph(
        y,
        f"При перестановке {cfg['top_k']} кандидатов и весе Edge {r.pc(cfg['alpha'])} изменение NDCG@10 составило {r.f(delta)}. Изменение p95 составило {r.f(diff, 1)} мс. Перестановка не может найти картинку, которая не попала в список кандидатов.",
    )
    y = r.paragraph(
        y + 8,
        "По умолчанию сайт использует исходную смесь. Режим «Общий + реранкер» доступен отдельно для сравнения. Кросс-энкодер ориентирован на русский язык. Для английского подкорпуса требуется своя контрольная выборка.",
        10.5,
        color=r.dim,
    )


def misses(r, model, key):
    r.start("Отложенная проверка   /   Анализ ошибок", "Почему теряется исходный мем")
    rows = r.read("results/test/errors.csv")
    n = sum(int(float(x["hit5"])) for x in rows)
    y = r.paragraph(
        134,
        f"В {len(rows)} из 160 запросов исходник не вошёл в первую пятёрку. В {n} таких случаях нашёлся другой релевантный мем. Слева показан исходник, справа первый найденный ответ. Приведены примеры из фиксированного списка ошибок test.",
    )
    examples = Path("experiments/error_review.json")
    if not examples.is_file():
        raise FileNotFoundError(
            "Review the real test misses and write experiments/error_review.json"
        )
    cases = r.js(examples)
    for case in cases:
        row = next(x for x in rows if x["query_id"] == case["query_id"])
        q = row["query_text"]
        target = row["target_meme_id"]
        result = row["top_5"].split()[0]
        assert case["top1"] == result
        y += 14
        r.rule(y)
        y += 22
        r.text(43, y, "«" + q + "»", 12, "M", r.teal)
        r.picture(target, 43, y + 10, 107, 111)
        r.picture(result, 162, y + 10, 107, 111)
        r.text(43, y + 136, "Цель  ·  " + target, 9, "M", r.dim)
        r.text(162, y + 136, "Первая  ·  " + result, 9, "M", r.dim)
        r.paragraph(y + 27, case["analysis"], 10.5, 288, 264, step=14, maxlines=8)
        y += 146
    r.paragraph(
        y + 19,
        "Это разбор отдельных случаев после фиксации системы. Для следующей итерации понадобится новая отложенная разметка. Все неудачные запросы и списки первых пяти кандидатов сохранены в results/test/errors.csv.",
        10.2,
        color=r.dim,
    )


def operations(r, model, vlm, ocr):
    r.start("Полный корпус   /   Google Drive", "От архивов до поискового индекса")
    d = r.js("data/full/memes.json")
    st = d["status"]
    meta = r.js("artifacts/indexes/full/meta.json")
    audit = r.js("artifacts/indexes/full/audit.json")
    vs = r.js("results/full/vlm/" + vlm + ".stats.json")
    y = r.paragraph(
        134,
        f"Четыре архива содержат {r.num(d['source_records'])} записей. В окончательный индекс вошли {r.num(st['kept'])} уникальных изображений. Исходные адреса и соответствия между дубликатами и сохранёнными изображениями находятся в data/full/sources.parquet.",
    )
    y = r.title(y + 16, "Что произошло при обработке")
    body = [
        [label, r.num(st.get(k, 0))]
        for k, label in [
            ("kept", "Сохранено изображений"),
            ("sha256", "Точные повторы SHA256"),
            ("phash", "Близкие дубликаты по правилу pHash"),
            ("empty_source", "Пустые файлы"),
            ("decode_error", "Повреждены и не прочитаны"),
        ]
    ]
    y = r.table(y, ["Статус", "Записей"], body, [43, 552], bold=[0])
    y = r.paragraph(
        y,
        f"Архивы ru дали {r.num(audit['language'].get('ru', 0))} записей, en — {r.num(audit['language'].get('en', 0))}. Совпадений SHA256 с валидацией {audit['shared_sha']}. Визуальная проверка пар на расстоянии pHash до 6 бит выявила один повтор мема y99 и два родственных шаблона. Для будущего обучения они отмечены в training_exclusions.parquet. В поиске доступны все три.",
        10.6,
    )
    y = r.title(y + 19, "Покрытие индекса")
    rows = [
        [
            label,
            r.num(audit["vectors"][k][0]),
            str(audit["vectors"][k][1]),
            r.f(meta["times_s"][k], 1),
        ]
        for k, label in [
            ("ocr", "Надпись OCR"),
            ("desc", "Составное описание"),
            ("caption", "Сцена"),
            ("meaning", "Смысл"),
        ]
    ]
    y = r.table(
        y, ["Канал", "Векторы", "Размерность", "Сборка, с"], rows, [43, 295, 426, 552]
    )
    os = audit["ocr_status"]
    y = r.paragraph(
        y,
        f"OCR не обнаружил текста в {r.num(os.get('no_text', 0))} случаях, ошибок обработки {os.get('error', 0)}. Для VLM получено {r.num(vs['ok'])} валидных JSON, число повторных попыток {r.num(vs['retries'])}. Суммарная генерация заняла {r.f(vs['total_s'] / 3600, 2)} ч, в среднем {r.f(vs['amortized_ms'], 0)} мс на изображение.",
    )
    r.paragraph(
        y + 8,
        "Сборка включает подготовку векторов и применимых индексов BM25. Длительность генерации суммирует активное время пакетов с повторами. Скачивание, ожидание данных и загрузка весов исключены. Сверены идентификаторы, нормы векторов, значения в NPY и Parquet.",
        10.2,
        color=r.dim,
    )
    index_timings(r, meta, vs, ocr)


def validation_index(r, model, vlm):
    r.start("Практика   /   Проверка на 100 мемах", "Как проверить поиск на сайте")
    from src.evidence import hyperlink

    meta = r.js("artifacts/indexes/validation/meta.json")
    audit = r.js("artifacts/indexes/validation/audit.json")
    d = r.js("data/full/memes.json")
    parity = r.js("results/validation/parity.json")
    equal = sum(v["same_list"] for v in parity.values())
    comparisons = sum(v["n"] for v in parity.values())
    cold = r.js("results/validation/api_switch.json")
    y = r.paragraph(
        134,
        f"В поисковом индексе {meta['count']} мемов. Основной вариант объединяет {r.MODELS[model]} и описания {r.VLMS[vlm]}. Визуальные режимы ищут текстовый запрос по изображениям, даже когда у мема нет надписи. Все данные остаются на ноутбуке.",
    )
    hyperlink(r, y + 5, "Открыть Memdex", "http://127.0.0.1:8731/")
    hyperlink(
        r, y + 25, "Открыть таблицу экспериментов", "http://127.0.0.1:8731/experiments"
    )
    hyperlink(r, y + 45, "Проверить API в браузере", "http://127.0.0.1:8731/docs")
    y = r.title(y + 83, "Что хранит индекс")
    rows = []
    for k, label in [
        ("ocr", "Распознанная надпись"),
        ("desc", "Составное описание"),
        ("caption", "Сцена"),
        ("meaning", "Смысл"),
    ]:
        count, dim = audit["vectors"][k]
        rows.append([label, str(count), str(dim)])
    for group, label in [
        ("vision", "Картинка · Qwen"),
        ("mistral", "Картинка · Mistral"),
    ]:
        v = r.js(f"artifacts/embeddings/{group}/validation/meta.json")
        rows.append([label, str(v["count"]), str(v["dimension"])])
    y = r.table(y, ["Канал", "Векторы", "Размерность"], rows, [43, 380, 552], step=20)
    y = r.paragraph(
        y,
        f"В {equal} из {comparisons} запросов к API на GPU состав и порядок первых десяти ответов совпали с офлайн-оценкой. Первый запрос после смены модели занял {r.f(cold['vision_ms'] / 1000, 1)} с для Qwen и {r.f(cold['mistral_ms'] / 1000, 1)} с для Mistral. В карточке ответа видны исходник, объяснение шутки и фактический OCR.",
        10.7,
    )
    y = r.title(y + 16, "Граница этой проверки")
    st = d["status"]
    y = r.paragraph(
        y,
        f"Дальше предстоит построить индекс Drive. Из {r.num(d['source_records'])} файлов осталось {r.num(st['kept'])} изображений. Удалено {r.num(st['sha256'])} точных повторов и {r.num(st['phash'])} близких дубликатов, исключено {st['empty_source'] + st['decode_error']} пустых или нечитаемых файлов. Три варианта OCR уже прошли весь корпус. Релевантность на полном индексе ещё не размечена.",
        10.6,
    )
    r.paragraph(
        y + 8,
        "Поиск на сайте и описания могут содержать ошибки и нежелательную лексику. Для школьной демонстрации следует заранее проверить выдачу. Внешнее распространение примеров требует проверки прав.",
        10.4,
        color=r.dim,
    )


def api_pages(r):
    r.start("Сайт и API   /   Валидация на 100 мемах", "Как быстро отвечает поиск")
    rows = r.read("results/validation/api_latency.csv")
    y = r.paragraph(
        134,
        "Один клиент, 80 запросов dev на метод после прогрева. Поиск включает расчёт эмбеддинга, кроме BM25. HTTP измерен от отправки текста до получения JSON с топ-10 на 127.0.0.1 без скачивания картинок. Визуальные модели проверены отдельными сериями.",
    )
    names = {
        "vision": "Картинка · Qwen",
        "mistral": "Картинка · Mistral",
        "auto": "Общий поиск",
        "bm25": "Слова BM25",
        "rrf": "RRF надписей",
        "ocr": "Векторы надписей",
        "desc": "Векторы описаний",
        "rerank": "Общий + Edge",
    }
    assert len(rows) == len(names) and {x["mode"] for x in rows} == set(names)
    y = r.title(y + 16, "Время ответа в миллисекундах")
    body = [
        [
            names[x["mode"]],
            *[
                r.f(x[k], 1)
                for k in (
                    "engine_ms_p50",
                    "engine_ms_p95",
                    "http_ms_p50",
                    "http_ms_p95",
                )
            ],
        ]
        for x in rows
    ]
    y = r.table(
        y,
        ["Метод", "Поиск p50", "Поиск p95", "HTTP p50", "HTTP p95"],
        body,
        [43, 273, 362, 454, 552],
        selected=[i for i, x in enumerate(rows) if x["mode"] == "auto"],
        lower=range(1, 5),
    )
    y = r.paragraph(
        y,
        "Все замеры относятся к валидационному индексу из 100 мемов на RTX 5060 Laptop. На полном каталоге Drive задержку запросов не измеряли. Первый запрос при смене модели включает загрузку весов.",
        10.3,
        step=14,
    )
    y = r.title(y + 16, "Приоритеты следующего эксперимента")
    for num, body in enumerate(
        [
            "Собрать независимые запросы к полному корпусу, включая английские и смешанные надписи. Выделить по семействам новый отложенный набор. На каждый запрос объединить первые десять позиций всех методов и разметить их вслепую двумя участниками.",
            "Подключить векторы изображений от команды CLIP. Сравнить на одном пуле поиск по сцене, текстовые каналы и их объединение. Отдельно измерить визуальные шутки без подписи, культурные отсылки и иронию.",
            "При добавлении данных проверять SHA256 и пересчитывать только изменившиеся представления. Сохранять версию модели, промпт и соответствие ID. На десятках тысяч векторов оставить точный поиск контрольной точкой при сравнении с приближёнными индексами.",
            "До публичной демонстрации проверить права на изображения и модерацию. Уточнить допустимые категории выдачи со школой и организаторами конкурса. Для демонстрации собрать проверенный список иллюстраций.",
        ],
        1,
    ):
        r.text(43, y, str(num).zfill(2), 11, "B", r.teal)
        y = r.paragraph(y, body, 10.3, 72, 478, step=13.5) + 7
    r.text(43, y + 2, "Локальный сайт и документация API", 10.5, "M", r.teal)
    r.c.linkURL(
        "http://127.0.0.1:8731/docs", (43, r.H - y - 6, 500, r.H - y + 12), relative=0
    )


def index_timings(r, meta, vs, ocr):
    import json

    from src.profiles import full_ocr

    r.start("Полный корпус   /   Производительность", "Сколько заняла индексация")
    mm = r.js("artifacts/embeddings/mistral/full/meta.json")
    cold = r.js("results/validation/api_switch.json")
    n = meta["count"]
    assert vs["n"] == mm["count"] == n
    assert mm["mode"] == "image" and mm["ocr"] is None

    def ocr_duration(profile):
        waves = full_ocr(profile).with_name("ocr_runs.jsonl").read_text().splitlines()
        return sum(json.loads(x)["seconds"] for x in waves)

    y = r.paragraph(
        134,
        f"Обработано {r.num(n)} изображений Drive. OCR запускали по мере поступления архивов. Надписи и описания можно использовать повторно при замене поисковой модели.",
    )
    stages = [
        ("OCR основной системы", ocr_duration(ocr)),
        ("Генерация описаний", vs["total_s"]),
        ("Основной индекс и Parquet", meta["elapsed_s"]),
    ]
    if "canonical" in meta:
        stages.append(("Векторы BGE-M3 для команды", meta["canonical"]["elapsed_s"]))
    stages.append(("Сборка визуального индекса Mistral", mm["seconds"]))
    y = r.title(y + 12, "Пакетная обработка на ноутбуке")
    y = r.table(
        y,
        ["Этап", "Секунды", "Минуты", "мс на мем"],
        [[name, r.f(s, 1), r.f(s / 60, 1), r.f(1000 * s / n, 1)] for name, s in stages],
        [43, 346, 445, 552],
        step=20,
    )
    y = r.paragraph(
        y,
        f"Для OCR сложены интервалы обработки архивов, для VLM — время пакетов. Сборка Mistral включает запись векторов. Само кодирование заняло {r.f(mm['encoder_s'] / 60, 1)} мин. Часть работ шла параллельно.",
        10.5,
        step=14,
    )
    y = r.title(y + 12, "Почему на полном корпусе один визуальный индекс")
    qwen = r.read("results/vision/dev.csv")
    chosen = next(
        x for x in r.read("results/mistral/dev.csv") if x["method"] == mm["method"]
    )
    assert len(qwen) == 24
    quality = ("hit5", "mrr10", "ndcg10", "recall10")
    costs = ("p95_ms", "index_ms")
    entries = [["Mistral"], ["Qwen · лучшие значения"]]
    for metric in quality + costs:
        best = max if metric in quality else min
        score = float(chosen[metric])
        limit = best(float(x[metric]) for x in qwen)
        assert score != limit and best(score, limit) == score
        decimals = 3 if metric in quality else 1
        entries[0].append(r.f(score, decimals))
        entries[1].append(r.f(limit, decimals))
    y = r.table(
        y,
        [
            "Dev · 240 запросов",
            "Hit@5",
            "MRR@10",
            "NDCG@10",
            "R@10",
            "p95, мс",
            "Индекс, мс",
        ],
        entries,
        [43, 208, 273, 346, 403, 471, 552],
        step=20,
        higher=range(1, 5),
        lower=[5, 6],
    )
    y = r.paragraph(
        y,
        "У Qwen3-VL-Embedding-2B в каждом столбце показан лучший результат из 24 вариантов прямого поиска. У Mistral выше все четыре метрики, ниже p95 запроса и время индексации одного мема. Поэтому для поиска по изображениям Drive оставили один индекс Mistral. Это отдельное решение только по dev. Основной режим Giga NF4 со смесью надписей и описаний по-прежнему тот, что зафиксирован до test.",
        10.5,
        step=14,
    )
    y = r.title(y + 12, "Бюджет на следующие 30 000 картинок")
    y = r.paragraph(
        y,
        f"При той же скорости генерация описаний займёт около {r.f(30000 * vs['total_s'] / n / 3600, 2)} ч, а кодирование изображений Mistral без OCR — {r.f(30000 * mm['encoder_s'] / n / 60, 1)} мин. Это линейная экстраполяция по полному корпусу. На время влияют длина ответа, разрешение и нагрев ноутбука.",
        10.5,
        step=14,
    )
    y = r.title(y + 12, "Смена модели на 100 мемах валидации")
    y = r.paragraph(
        y,
        f"Первый HTTP-запрос после перехода с общего поиска на Mistral занял {r.f(cold['mistral_ms'] / 1000, 2)} с, при возврате к общему поиску — {r.f(cold['mistral_to_auto_ms'] / 1000, 2)} с. Это одиночные замеры. Следующая страница показывает задержки после прогрева.",
        10.5,
        step=14,
    )
    r.paragraph(
        y + 8,
        "При смене кодировщика сервер освобождает предыдущую модель перед загрузкой следующей. Для демонстрации на 8 ГБ видеопамяти удобнее проверять запросы сериями в одном режиме.",
        10.2,
        step=14,
        color=r.dim,
    )


def decision_page(r, model, key):
    """Side-by-side results for the same held-out queries and three frozen profiles."""
    import pyarrow.parquet as pq

    from src.evaluate import save_csv

    r.start("Сравнение   /   160 запросов test", "В каком режиме искать")
    query_groups = {
        q["query_id"]: q
        for q in pq.read_table(
            "data/queries.parquet", filters=[("split", "=", "test")]
        ).to_pylist()
    }
    blank = {
        v["id"]
        for v in pq.read_table("data/ocr_ground_truth.parquet").to_pylist()
        if not v["text"]
    }
    series = []
    data = r.R / "test" / model / "rankings.parquet"
    for folder, label in [(None, "Смесь"), ("mistral", "Mistral"), ("vision", "Qwen")]:
        method = (
            key
            if not folder
            else r.js("experiments/" + folder + "_frozen.json")["method"]
        )
        path = data if not folder else r.R / folder / "test_rankings.parquet"
        ranks = pq.read_table(path, filters=[("method", "=", method)]).to_pylist()
        assert len(ranks) == 160
        series.append((label, method, {v["query_id"]: v for v in ranks}))
    groups = [
        ("text", "Надпись"),
        ("visual", "Сцена"),
        ("meaning", "Смысл"),
        ("situation", "Ситуация"),
        ("blank", "Без подписи"),
    ]
    metrics = [
        "hit1",
        "hit5",
        "mrr10",
        "ndcg10",
        "recall10",
        "map10",
        "target5",
        "target10",
        "target_mrr",
    ]
    out = []
    body = []
    for group, name in groups:
        ids = [
            i
            for i, q in query_groups.items()
            if q["query_type"].replace("_extra", "") == group
            or (group == "blank" and q["target_meme_id"] in blank)
        ]
        row = [name, str(len(ids))]
        for label, method, vals in series:
            rec = {k: sum(vals[i][k] for i in ids) / len(ids) for k in metrics}
            out.append(dict(group=group, method=method, n=len(ids), **rec))
            row.extend([r.pc(rec["hit5"]), r.f(rec["ndcg10"])])
        body.append(row)
    save_csv(r.R / "test/frozen_groups.csv", out)
    y = r.paragraph(
        134,
        "У Mistral самый высокий средний NDCG@10 из трёх выбранных режимов. Для запросов по ситуации лучше сработала смесь OCR и описания. Доли Hit@5 показывают, как часто есть хотя бы один подходящий ответ в первой пятёрке.",
    )
    y = r.title(y + 13, "Для каждого режима приведены Hit@5 и NDCG@10")
    for x, label in [(297, "Смесь"), (423, "Mistral"), (549, "Qwen")]:
        r.text(x - 42, y + 1, label, 10.4, "M", r.ink, True)
    y = r.table(
        y + 10,
        ["Запрос", "N", "Hit@5", "NDCG@10", "Hit@5", "NDCG@10", "Hit@5", "NDCG@10"],
        body,
        [43, 166, 224, 297, 350, 423, 477, 552],
        across=[[2, 4, 6], [3, 5, 7]],
        step=23,
        size=9.6,
    )
    y = r.paragraph(
        y,
        "Строка без подписи объединяет все 24 запроса к шести визуальным шуткам и пересекается с тремя предыдущими строками. Разбивка на девять метрик сохранена в results/test/frozen_groups.csv.",
        10.4,
        color=r.dim,
    )
    y = r.title(y + 15, "Как интерпретировать различия")
    for label, desc in [
        (
            "Сцена",
            "У Mistral все 40 исходников по описаниям сцены вошли в первую пятёрку, у Qwen — 38, у смеси — 35. На более крупном индексе станет больше визуально похожих кандидатов.",
        ),
        (
            "Ситуация",
            "Из 40 запросов по ситуации смесь вернула подходящий мем в 28 случаях, Mistral в 26 и Qwen в 21. Для ответов вроде «когда обсуждают меня при мне» нужны примеры реального употребления.",
        ),
        (
            "Скорость",
            "Для быстрой первой индексации стоит проверить Mistral на отдельной выборке из Drive. Она работает без предварительного OCR и генерации. Для поиска по словам и объяснения шуток полезны отдельные надписи и описания.",
        ),
        (
            "Решение",
            "В рабочем режиме сохранена смесь, выбранная на dev. Для разницы NDCG@10 Mistral и смеси парный 95%-й интервал пересекает ноль. Смена основного метода по результатам test потребует новой независимой проверки.",
        ),
    ]:
        r.text(43, y, label, 10.6, "M", r.teal)
        y = r.paragraph(y, desc, 10.5, 124, 428, step=14.5) + 10


def choice_page(r, model, key, procedures):
    """Explain the entire ranking, preserving the original dev-only selection."""
    default = model, key
    q35 = "nf4", "qwen35_2b_balanced_cyr_small:mix40:dense"
    mistral = "mistral", r.js("experiments/mistral_frozen.json")["method"]
    labels = {
        default: "Qwen3-VL 4B · 40%",
        q35: "Qwen3.5 2B · 40%",
        (q35[0], q35[1].replace("mix40", "mix20")): "Qwen3.5 2B · 20%",
        mistral: "Mistral MM 1B",
        ("qv", r.js("experiments/vision_frozen.json")["method"]): "Qwen3-VL Emb 2B",
    }

    def pair(x):
        return x["model"], x["method"]

    def ranked(rows):
        return sorted(rows, key=lambda a: -float(a["quality"]))

    def panel(y, rows):
        body, selected = [], []
        for i, x in enumerate(ranked(rows), 1):
            if pair(x) not in labels:
                continue
            if pair(x) == default:
                selected.append(len(body))
            body.append(
                [
                    labels[pair(x)],
                    str(i),
                    *[
                        r.f(x[k], 4)
                        for k in ("quality", "hit5", "mrr10", "ndcg10", "recall10")
                    ],
                    r.f(x["p95_ms"], 1),
                    r.f(x["index_ms"], 1),
                ]
            )
        assert len(body) == len(labels) and len(selected) == 1
        return r.table(
            y,
            [
                "Вариант",
                "Место",
                "Среднее",
                "Hit@5",
                "MRR@10",
                "NDCG@10",
                "R@10",
                "p95",
                "Индекс",
            ],
            body,
            [43, 165, 221, 272, 334, 399, 451, 493, 552],
            step=19,
            size=9.25,
            selected=selected,
            higher=range(2, 7),
            lower=[7, 8],
        )

    dev = ranked(procedures)
    test = ranked(r.read(r.R / "test/all_procedures.csv"))
    assert [pair(x) for x in dev[:3]] == [
        q35,
        (q35[0], q35[1].replace("mix40", "mix20")),
        default,
    ]
    eligible = [
        x for x in dev if float(x["p95_ms"]) <= 50 and float(x["index_ms"]) <= 1000
    ]
    assert (
        pair(eligible[0]) == default
        and pair(test[0]) == q35
        and pair(test[1]) == mistral
    )
    n = r.js("data/full/memes.json")["status"]["kept"]

    def hours(x):
        return r.f(n * float(x["index_ms"]) / 3_600_000, 2)

    r.start("Решение   /   Качество и время", "Почему выбран именно этот режим")
    y = r.paragraph(
        134,
        f"Место среди {r.num(len(dev))} вариантов определяет среднее четырёх метрик с равным весом. Синим отмечен основной режим сайта. Время в мс. p95 измерен на прогретом поиске без HTTP. Индекс показывает сумму времени этапов на один мем.",
        10.9,
        step=15,
    )
    y = r.title(y + 11, "Выбор на dev  ·  240 запросов")
    y = panel(y, dev)
    y = r.paragraph(
        y,
        f"После первых опытов на dev для ноутбука задали лимиты 1 000 мс на мем и 50 мс на запрос по p95. Цель — оставить время на пересборку и проверку в пределах 15 часов. Среди смесей с OCR 512 и полным промптом победила Qwen3-VL-4B. Она же первая среди всех {len(eligible)} вариантов в пределах обоих лимитов.",
        10.6,
        step=14.5,
    )
    y = r.paragraph(
        y + 6,
        f"Без лимитов лидирует Qwen3.5-2B. На {r.num(n)} изображений её поиск потребовал бы около {hours(dev[0])} ч индексации против {hours(eligible[0])} ч у основного варианта. Это прогноз по dev без дополнительных индексов и загрузки моделей.",
        10.6,
        step=14.5,
    )
    y = r.title(y + 12, "Финальная проверка на test  ·  160 запросов")
    y = panel(y, test)
    intervals = {
        (x["model"], x["method"]): x
        for x in r.read(r.R / "test/intervals.csv")
        if x["metric"] == "ndcg10"
    }

    def bounds(p):
        a = intervals[p]
        return (
            "от "
            + r.f(a["delta_lo"], 4).replace("-", "−")
            + " до +"
            + r.f(a["delta_hi"], 4)
        )

    y = r.paragraph(
        y,
        f"На test по среднему лидирует Qwen3.5-2B с долей OCR 40%. У Mistral выше NDCG и MRR, а индексация быстрее. Парный 95%-й интервал разницы NDCG с основным режимом для Qwen3.5 — {bounds(q35)}, для Mistral — {bounds(mistral)}. Оба включают ноль.",
        10.7,
        step=14.5,
    )
    y = r.paragraph(
        y + 6,
        "Основной режим зафиксирован до открытия test. Чтобы выбрать другой по этим результатам и независимо его проверить, нужна новая выборка. Для быстрой индексации первым кандидатом остаётся Mistral.",
        10.6,
        step=14.5,
    )
    r.paragraph(
        y + 7,
        "Процент означает вес OCR. Обе смеси используют Cyrillic Small и Giga 3,45B NF4. В двух визуальных режимах Mistral ищет только по картинке, Qwen3-VL-Embedding-2B добавляет 40% сходства с OCR. Зелёная ячейка показывает лучший результат среди приведённых строк. Для времени и ошибок лучше меньше.",
        10,
        step=13.7,
        color=r.dim,
    )
