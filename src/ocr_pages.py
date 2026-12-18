"""Paired CPU latency and OCR uncertainty."""


def matched(r, selected):
    scores = {x["variant"]: x for x in r.read("results/ocr/dev.csv")}
    path = "results/ocr/fresh/"
    a = r.read(path + "latency_dev.csv")
    b = r.read(path + "latency_medium_dev.csv")
    if not all(x["variant"] in scores for x in a + b):
        return
    r.start("Распознавание   /   Парные замеры", "Помогает ли INT8 распознаванию")
    y = r.paragraph(
        134,
        "Детектор PP-OCRv5 mobile, ограничение 512 пикселей. Внутри каждой серии по очереди проверены разные распознаватели на одних и тех же 60 картинках dev. Зафиксированы два физических ядра AMD Ryzen 7 260, один процесс и два потока. Порядок моделей менялся.",
    )

    def grid(y, group, labels):
        rows = []
        for x, label in zip(group, labels, strict=True):
            o = scores[x["variant"]]
            rows.append(
                [
                    label,
                    r.pc(o["cer"]),
                    r.pc(o["wer"]),
                    *[r.f(x[k], 1) for k in ("mean_ms", "median_ms", "p95_ms")],
                ]
            )
        return r.table(
            y,
            ["Профиль", "CER", "WER", "Среднее, мс", "p50, мс", "p95, мс"],
            rows,
            [43, 221, 287, 389, 467, 552],
            lower=range(1, 6),
            selected=[i for i, x in enumerate(group) if x["variant"] == selected],
            step=23,
        )

    y = r.title(y + 18, "Cyrillic Small  ·  180 замеров на вариант")
    y = grid(y, a, ["FP32", "Dynamic INT8", "Static INT8"])
    y = r.paragraph(
        y,
        "Динамическая квантизация затронула MatMul. Основная масса параметров приходится на свёртки. Для статической квантизации также перевели свёртки и использовали отдельные фрагменты Drive без разметки. Средняя задержка почти не изменилась, у статического варианта выросла доля ошибок по словам.",
        10.7,
    )
    y = r.title(y + 18, "Размер распознавателя  ·  120 замеров на вариант")
    y = grid(y, b, ["Small FP32", "Medium FP32"])
    quality = {
        x["method"]: r.f(x["quality"], 4)
        for x in r.read("results/dev/all_procedures.csv")
        if x["model"] == "nf4"
    }
    sm, med = (
        quality[f"qwen3vl4_q4_balanced_cyr_{size}:mix40:dense"]
        for size in ("small", "medium")
    )
    y = r.paragraph(
        y,
        f"У Medium задержка в 3,09 раза выше, WER ниже на 1,98 п. п. Интервал разности WER от −4,48 до +0,32 п. п. включает ноль. В поиске на dev с Qwen3-VL-4B, Giga NF4 и 40% OCR среднее четырёх метрик у Small составило {sm}, у Medium — {med}.",
        10.6,
    )
    y = r.title(y + 18, "Смена распознавателя относительно ESlav")
    rows = []
    for rec in r.read(path + "paired_dev.csv"):
        if not rec["variant"].startswith(
            ("v5_mobile_cyr_medium", "v5_mobile_cyr_small")
        ) or any(k in rec["variant"] for k in ("dynamic", "int8")):
            continue
        label = rec["variant"].split("_")[3].title() + " · " + rec["metric"].upper()
        rows.append(
            [
                label,
                *[r.f(100 * float(rec[k]), 2) for k in ("delta", "ci025", "ci975")],
                rec["better"],
                rec["worse"],
            ]
        )
    y = r.table(
        y,
        ["Профиль", "Δ, п. п.", "Нижняя", "Верхняя", "Лучше", "Хуже"],
        rows,
        [43, 242, 331, 415, 483, 552],
        step=17.5,
    )
    r.paragraph(
        y,
        "Парный бутстрэп по изображениям, 10 000 повторов. Для доли ошибок отрицательная разница означает улучшение. Справа указано число изображений, на которых количество правок уменьшилось или увеличилось.",
        10.2,
        color=r.dim,
    )


def heldout(r, selected):
    r.start("Распознавание   /   40 мемов test", "Все 26 вариантов OCR на test")
    dev = sorted(r.read("results/ocr/dev.csv"), key=lambda x: float(x["cer"]))
    alg = {x["variant"]: x for x in r.read("results/ocr/test.csv")}
    boxes = {x["variant"]: x for x in r.read("results/ocr/boxes_test.csv")}
    assert set(alg) == set(boxes) == {x["variant"] for x in dev}
    y = r.paragraph(
        134,
        "Порядок строк задан ошибкой по символам на dev. В таблице приведены только отложенные измерения. Синяя отметка указывает на основной OCR. Пропуски посчитаны геометрически. Ложное обнаружение проверялось на шести мемах без авторской надписи.",
        10.8,
        step=14,
    )
    body = []
    idx = []
    for i, rec in enumerate(dev):
        k = rec["variant"]
        x = alg[k]
        label = k
        for a, b in [
            ("v5_mobile", "v5 mob"),
            ("v5_server", "v5 srv"),
            ("v6_small", "v6 S"),
            ("v6_tiny", "v6 T"),
            ("v6_medium", "v6 M"),
            ("cyr_small", "Cyr S"),
            ("cyr_tiny", "Cyr T"),
            ("cyr_medium", "Cyr M"),
            ("easy", "EasyOCR"),
            ("_cpu", ""),
            ("_gpu", " GPU"),
            ("_original", ""),
            ("int8", "INT8"),
            ("dynamic", "dyn"),
            ("sharpen", "резкость"),
            ("contrast", "контраст"),
            ("upscale", "увеличение"),
            ("_", " "),
        ]:
            label = label.replace(a, b)
        if k == selected:
            idx.append(i)
        body.append(
            [
                label,
                r.pc(x["cer"]),
                r.pc(x["wer"]),
                boxes[k]["missed"],
                x["no_text_fp"],
                r.f(x["mean_ms"], 0),
                r.f(x["p95_ms"], 0),
            ]
        )
    y = r.table(
        y + 8,
        ["Конфигурация", "CER", "WER", "Проп.", "Ложн.", "Ср., мс", "p95, мс"],
        body,
        [43, 236, 295, 352, 411, 482, 552],
        step=17.6,
        size=9.4,
        selected=idx,
        lower=range(1, 7),
    )
    r.paragraph(
        y,
        "T, S, M — Tiny, Small и Medium. Cyr обозначает кириллический распознаватель v6. У v5 без Cyr используется ESlav. Измерения на CPU, кроме отмеченного запуска EasyOCR на GPU. Обозначение dyn относится к динамическому INT8 для MatMul, INT8 у Cyr S — к статической квантизации. Полные названия в results/ocr/test.csv.",
        10.3,
        step=14,
        color=r.dim,
    )
