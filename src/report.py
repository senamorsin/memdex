"""Generate a vector PDF exclusively from measured local artefacts."""

import csv
import json
import math
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pyarrow.parquet as pq
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from src.profiles import source

R = Path("results")
W, H = 595, 842
X, Y = 43, 552
for name, s in [("U", "R"), ("M", "M"), ("B", "B")]:
    fm.registerFont(
        TTFont(name, "/usr/share/fonts/truetype/ubuntu/Ubuntu-" + s + ".ttf")
    )
ink = "#16262A"
dim = "#506268"
line = "#D5DCDC"
teal = "#046B60"
blue = "#345E9B"
winner = "#006344"
frontier = "#985922"


def read(file):
    with open(file) as h:
        return list(csv.DictReader(h))


def js(file):
    return json.loads(Path(file).read_text())


def f(x, n=3):
    rounded = Decimal(str(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    return f"{rounded:.{n}f}".replace(".", ",")


def pc(x):
    return f(100 * Decimal(str(x)), 1) + "%"


def num(x):
    return f"{int(x):,}".replace(",", " ")


def width(s, size, font):
    return fm.stringWidth(s, font, size)


def text(x, y, s, size=11, font="U", color=ink, right=False):
    s = str(s)
    if right:
        x -= width(s, size, font)
    if x < 20 or x + width(s, size, font) > W - 20 or y > H - 25:
        raise ValueError((page, y, x, s))
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, H - y, s)


def rule(y, x=X, end=Y, col=line, w=0.65):
    c.setLineWidth(w)
    c.setStrokeColor(HexColor(col))
    c.line(x, H - y, end, H - y)


def paragraph(y, s, size=11.4, x=X, w=Y - X, color=ink, step=16, maxlines=20):
    buf = ""
    lines = []
    for word in s.split():
        trial = (buf + " " + word).strip()
        if width(trial, size, "U") > w and buf:
            lines.append(buf)
            buf = word
        else:
            buf = trial
    if buf:
        lines.append(buf)
    if len(lines) > maxlines:
        lines = lines[:maxlines]
        lines[-1] = lines[-1][:-3] + "…"
    if y + step * (len(lines) - 1) > 780:
        raise ValueError(("footer", page, y, len(lines), s[:22]))
    for l in lines:
        text(x, y, l, size, color=color)
        y += step
    return y


def title(y, s):
    text(X, y, s, 15, "M")
    return y + 23


def start(label, name):
    global page, legend
    legend = set()
    if page:
        c.showPage()
    page += 1
    c.bookmarkPage(str(page))
    c.addOutlineEntry(name, str(page))
    text(X, 42, "memdex", 16, "B", teal)
    text(Y, 41, label.upper(), 9.2, "M", dim, True)
    rule(56)
    text(X, 98, name, 25, "B")
    rule(791)
    text(
        X,
        811,
        "Сириус    /    Мультимодальный поиск мемов    /    "
        + (
            "Итоги валидации"
            if validation
            else "Итоговый отчёт"
            if final
            else "Промежуточный отчёт · dev"
        ),
        9,
        "U",
        dim,
    )
    text(Y, 811, str(page).zfill(2), 10, "M", teal, True)


def mark(y, height=12):
    c.setFillColor(HexColor(blue))
    c.rect(X - 8, H - y - height, 3, height, stroke=0, fill=1)


def key_for_tables(selected, highlight):
    if selected and "selected" not in legend:
        mark(108, 9)
        text(X, 116, "Выбор на dev", 9.1, "M", blue)
        legend.add("selected")
    if highlight and "best" not in legend:
        c.setFillColor(HexColor("#D7F3E4"))
        c.rect(145, H - 117, 10, 9, stroke=0, fill=1)
        text(
            161,
            116,
            "Лучшие значения метрики среди показанных вариантов с учётом округления",
            9.1,
            "M",
            winner,
        )
        legend.add("best")


def leading_cells(rows, higher, lower, across):
    """Compare only like metrics. A tie at the displayed precision shares the highlight."""
    best = set()

    def pick(cells, direction):
        scores = {
            (i, j): Decimal(str(rows[i][j]).rstrip("%").replace(",", "."))
            for i, j in cells
            if rows[i][j] != "—"
        }
        if len(set(scores.values())) > 1:
            target = direction(scores.values())
            best.update(k for k, v in scores.items() if v == target)

    for columns, direction in [(higher, max), (lower, min)]:
        for column in columns:
            pick(((i, column) for i in range(len(rows))), direction)
    for group in across:
        for i in range(len(rows)):
            pick(((i, j) for j in group), max)
    return best


def table(
    y,
    header,
    rows,
    cols,
    bold=(),
    step=22,
    size=9.6,
    *,
    selected=(),
    higher=(),
    lower=(),
    across=(),
):
    best = leading_cells(rows, higher, lower, across)
    key_for_tables(selected, best)
    rule(y, col=dim, w=0.8)
    for i, vals in enumerate([header] + rows):
        if i - 1 in selected:
            mark(y + step * 0.19, step * 0.62)
        prev = 0
        for j, (x, s) in enumerate(zip(cols, vals, strict=True)):
            lead = (i - 1, j) in best
            chosen = i - 1 in selected and j == 0
            font = "M" if not i or lead or chosen or i - 1 in bold else "U"
            col = dim if i == 0 else winner if lead else blue if chosen else ink
            left = x - width(str(s), size, font) if j else x
            if left < prev + 4:
                raise ValueError(("overlap", page, s, vals))
            prev = x if j else x + width(str(s), size, font)
            if lead:
                c.setFillColor(HexColor("#D7F3E4"))
                c.roundRect(
                    left - 2.5,
                    H - y - step * 0.69 - 3,
                    x - left + 5,
                    size + 4,
                    2,
                    stroke=0,
                    fill=1,
                )
            text(x, y + step * 0.69, s, size, font, col, j > 0)
        y += step
        if not i:
            rule(y)
    rule(y, col=dim, w=0.8)
    return y + 19


def bars(y, values, step=24):
    end = 504
    best = f(max(v for _, v, _ in values))
    for label, v, chosen in values:
        if chosen:
            mark(y - 9, 10)
        lead = f(v) == best
        text(X, y, label, 10, "M" if chosen else "U", blue if chosen else ink)
        x = 213
        rule(y - 3, x, end, line, 0.55)
        rule(y - 3, x, x + (end - x) * v, winner if lead else "#83969C", 8)
        text(Y, y, f(v), 10, "M", winner if lead else ink, True)
        y += step
    return y


def picture(id, x, y, w, h):
    c.drawImage(
        "data/images/" + id + ".jpg",
        x,
        H - y - h,
        width=w,
        height=h,
        preserveAspectRatio=True,
        anchor="c",
    )


def scatter(y, rows):
    x0 = 78
    x1 = 535
    h = 162
    top = y
    limits = [float(a["index_ms"]) for a in rows]
    low = min(1.5, math.log10(min(limits)) - 0.05)
    high = max(3.5, math.log10(max(limits)) + 0.05)

    def xx(v):
        return x0 + (x1 - x0) * (math.log10(v) - low) / (high - low)

    maxscore = max(0.8, math.ceil(max(float(a["ndcg10"]) for a in rows) * 5) / 5)

    def yy(v):
        return top + h * (1 - v / maxscore)

    for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        if v > maxscore:
            continue
        rule(yy(v), x0, x1)
        text(x0 - 8, yy(v) + 3, f(v, 1), 9, "U", dim, True)
    for v in [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]:
        if not x0 <= xx(v) <= x1:
            continue
        text(xx(v) - 6, yy(0) + 15, str(v), 9, "U", dim)
    best = -1
    front = []
    for row in sorted(rows, key=lambda a: (float(a["index_ms"]), -float(a["ndcg10"]))):
        cost = float(row["index_ms"])
        score = float(row["ndcg10"])
        x = xx(cost)
        yp = yy(score)
        assert x0 <= x <= x1 and top <= yp <= top + h
        if score > best:
            front.append((x, yp))
            best = score
        c.setFillColor(HexColor("#92A4AE"))
        c.circle(x, H - yp, 1.9, fill=1, stroke=0)
    c.setStrokeColor(HexColor(frontier))
    c.setLineWidth(1.3)
    c.setFillColor(HexColor(frontier))
    for j, (x, yp) in enumerate(front):
        if j:
            c.line(front[j - 1][0], H - front[j - 1][1], x, H - yp)
        c.circle(x, H - yp, 3.3, fill=1, stroke=0)
    text(
        X,
        top + h + 37,
        "Время индексации одного изображения, мс · логарифмическая шкала",
        9.8,
        "U",
        dim,
    )
    return top + h + 60


MODELS = {
    "nf4": "Giga 3,45B NF4",
    "qv": "Qwen3-VL Emb 2B",
    "bgecpu": "BGE-M3 CPU FP32",
    "bge8": "BGE-M3 CPU INT8",
    "giga": "Giga 480M BF16",
    "kasya": "Kasya 150M W8",
    "kasya16": "Kasya 150M FP16",
    "mini": "Mini FRIDA FP16",
    "arctic": "Arctic L v2 INT8",
    "bge": "BGE-M3 GPU FP16",
    "e5": "E5-small INT8",
}
VLMS = {
    "qwen3vl4_q4": "Qwen3 4B · фото",
    "qwen3vl4_q4_ocr": "Qwen3 4B · 960",
    "qwen3vl4_q4_ocr_v160": "Qwen3 4B · кратко",
    "qwen3vl4_q4_balanced": "Qwen3 4B · 512",
    "qwen35_2b_balanced": "Qwen3.5 2B · 512",
    "lfm3_2b_balanced": "LFM3 2B · 512",
}


def compare_rows(rows, labels):
    return [
        [
            label,
            *[f(r[t]) for t in ["hit5", "mrr10", "ndcg10", "recall10", "target5"]],
            f(r["p95_ms"], 3 if float(r["p95_ms"]) < 1 else 1),
        ]
        for label, r in zip(labels, rows)
    ]


def compare(y, rows, labels, selected=()):
    return table(
        y,
        ["Поиск", "Hit@5", "MRR@10", "NDCG@10", "R@10", "Цель@5", "p95, мс"],
        compare_rows(rows, labels),
        [X, 230, 285, 351, 409, 479, Y],
        selected=selected,
        higher=range(1, 6),
        lower=[6],
    )


def generate():
    global final, validation, page, c
    validation = "--validation" in sys.argv
    final = "--final" in sys.argv or validation
    path = R / (
        "Memdex-validation.pdf"
        if validation
        else "Memdex.pdf"
        if final
        else "Memdex-dev.pdf"
    )
    tmp = path.with_suffix(".tmp")
    c = Canvas(str(tmp), pagesize=(W, H))
    c.setTitle("Memdex  /  Поиск мемов по тексту, сцене и смыслу")
    c.setAuthor("Memdex · исследовательский прототип")
    page = 0
    dev = read(R / "dev/comparison.csv")
    if final:
        selected = js("experiments/frozen.json")["production"]
        key = selected["vlm"] + ":" + selected["method"] + ":dense"
        model = selected["model"]
        test = read(R / "test/comparison.csv")
        scores = test
    else:
        selected = next(
            r
            for r in dev
            if "balanced" in r["method"]
            and ":mix" in r["method"]
            and float(r["index_ms"]) <= 1000
            and float(r["p95_ms"]) <= 50
        )
        key = selected["method"]
        model = selected["model"]
        scores = dev
    ocr = source(key.split(":")[0])
    vlm = key.split(":")[0]
    weight = int(key.split(":")[1][3:])

    def get(method, rows=scores, encoder=model):
        return next(r for r in rows if r["method"] == method and r["model"] == encoder)

    chosen = get(key)
    ref = get(ocr + ":dense")
    split = "test" if final else "dev"
    gt = pq.read_table("data/qrels.parquet").to_pylist()
    counts = Counter(r["relevance"] for r in gt)
    multi = sum(
        v > 1 for v in Counter(r["query_id"] for r in gt if r["relevance"] > 0).values()
    )
    procedures = read(R / "dev/all_procedures.csv")
    unique = len(procedures)
    n_visual = sum(r["method"].startswith(("visual-", "mistral-")) for r in procedures)
    start("Выводы", "Как найти мем, если забыл надпись")
    profiles = {v["method"].split(":")[0] for v in dev}
    encoders = {v["model"] for v in dev}
    vision = [v for v in profiles if v in VLMS]
    n_ocr = len(profiles) - len(vision)
    y = paragraph(
        134,
        f"Проверено {num(unique)} разных схем поиска. В сравнении {n_ocr} конфигураций OCR, {len(vision)} режимов генерации описаний и {len(encoders)} вариантов текстового кодирования. В каждом опыте поиск идёт по 100 мемам.",
        12.4,
        step=18,
    )
    y = title(
        y + 12,
        "Отложенная проверка  ·  160 запросов"
        if final
        else "Подбор на dev  ·  240 запросов",
    )
    front = [get(m) for m in (ocr + ":lemma", ocr + ":dense", vlm + ":dense", key)]
    labels = [
        "BM25 по надписям",
        "Векторы надписей",
        "Векторы описаний",
        "Основная смесь",
    ]
    if final:
        v = js("experiments/vision_frozen.json")
        front.append(
            next(r for r in read(R / "vision/test.csv") if r["method"] == v["method"])
        )
        labels.append("Qwen · картинка и OCR")
        m = js("experiments/mistral_frozen.json")
        front.append(
            next(r for r in read(R / "mistral/test.csv") if r["method"] == m["method"])
        )
        labels.append("Mistral · картинка")
        front.append(get("qwen35_2b_balanced_cyr_small:mix40:dense", encoder="nf4"))
        labels.append("Смесь · Qwen3.5 2B")
    y = compare(y, front, labels, [3])
    y = paragraph(
        y,
        f"Основной режим нашёл подходящий мем в первой пятёрке для {pc(chosen['hit5'])} запросов. Именно исходная картинка вошла в пятёрку в {pc(chosen['target5'])} случаев.",
        11.1,
    )
    y = title(y + 12, "NDCG@10   ·   выше лучше")
    y = bars(
        y + 10,
        [
            (s, float(a["ndcg10"]), i == 3)
            for i, (s, a) in enumerate(zip(labels, front, strict=True))
        ],
        step=16 if final else 24,
    )
    y = paragraph(
        y + 13,
        f"В основной смеси {weight}% веса получает надпись и {100 - weight}% описание. При пустом OCR остаётся описание. Текст кодирует {MODELS[model]}, сцену описывает {VLMS[vlm]}.",
    )
    y = title(y + 10, "Что можно заключить из эксперимента")
    if final:
        intervals = js(R / "test/bootstrap.json")
        lo, hi = intervals["delta_ocr_dense"]
        y = paragraph(
            y,
            f"При заданных лимитах на dev победила основная смесь. На test по среднему метрик лидирует смесь с Qwen3.5, по NDCG — Mistral. Разница NDCG основной смеси с векторным поиском по OCR составила {f(float(chosen['ndcg10']) - float(ref['ndcg10']))}. Парный 95%-й интервал по изображениям от {f(lo)} до {f(hi)}.",
        )
    else:
        y = paragraph(
            y,
            "Пока показаны только результаты подбора. Числа могут быть завышены из-за выбора вариантов на тех же запросах. Итоговый метод фиксируется до открытия test.",
        )
    paragraph(
        y + 11,
        "Эти показатели относятся к валидационной сотне. Для полного каталога требуется своя разметка. Вычисления выполнены локально на RTX 5060 Laptop 8 ГБ и CPU, 32 ГБ ОЗУ.",
        color=dim,
    )
    if final:
        from src.final_pages import choice_page, decision_page

        choice_page(sys.modules[__name__], model, key, procedures)
        decision_page(sys.modules[__name__], model, key)
    from src.local_pages import shortlist

    shortlist(sys.modules[__name__], dev, scores, model, key, split)
    from src.vision_pages import page as vision_page, mistral_page

    vision_page(sys.modules[__name__], split, scores, model, key, ocr)
    mistral_page(sys.modules[__name__], split, chosen)
    start("Данные", "Изображения, запросы и оценки")
    y = paragraph(
        134,
        "После визуального отбора оставлены 60 изображений yaneivan/memes_caption и 40 foldl/rumeme-desc. В начале источников повторяются сюжеты в разных разрешениях. В выборке нет совпадений SHA256 и пар с расстоянием pHash до 9 бит включительно.",
    )
    for j, (id, label) in enumerate(
        [
            ("y35", "Без подписи"),
            ("y27", "Переписка"),
            ("f323", "Несколько блоков"),
            ("y3", "Два алфавита"),
        ]
    ):
        x = X + 130 * j
        picture(id, x, y + 7, 117, 105)
        text(x, y + 128, label, 9.5, "M")
    y = table(
        y + 149,
        ["Часть", "Мемы", "Без подписи", "Запросы", "yaneivan", "foldl"],
        [
            ["Dev", "60", "9", "240", "36", "24"],
            ["Test", "40", "6", "160", "24", "16"],
            ["Весь индекс", "100", "15", "400", "60", "40"],
        ],
        [X, 220, 323, 406, 487, Y],
        bold=[2],
    )
    y = paragraph(
        y,
        "На каждое изображение составлены запросы по надписи, сцене, смыслу и ситуации. Для 15 мемов без подписи вместо первого дан второй смысловой запрос. У двух есть надписи на предметах. В эталон входят смысловые блоки шутки. Среди остальных 85 преобладает кириллица. Отбор целевой, в нём встречаются старые форматы и шутки периода пандемии.",
    )
    y = title(y + 20, "Когда правильных ответов несколько")
    y = paragraph(
        y,
        f"В закрытом каталоге 40 000 пар. Для каждого запроса зафиксированы подходящие ответы. Остальным внутри каталога присвоен ноль. Всего {counts[2]} полных и {counts[1]} частичных совпадений. У {multi} запросов больше одного подходящего изображения. Объединение первых десяти позиций разных методов на {split} содержит {num(pq.ParquetFile(R / split / 'pool.parquet').metadata.num_rows)} уникальных пар. Для всех есть оценки.",
    )
    y = paragraph(
        y + 8,
        "Hit@5, MRR@10 и Recall@10 считают положительными уровни 1 и 2. Для NDCG@10 выигрыш равен 2 в степени релевантности минус 1, дисконт — log₂(позиция + 1). Цель@5 учитывает только исходный мем. Неразмеченные пары исключаются.",
        10.6,
    )
    paragraph(
        y + 7,
        "Разметка выполнена ИИ-ассистентом по просмотренным изображениям. Для конкурса нужна независимая проверка людьми. Эталоны и синтетические запросы не попадали в поисковые документы.",
        10.4,
        color=dim,
    )
    start("Распознавание", "Что теряет OCR")
    ocr_rows = {r["variant"]: r for r in read(R / "ocr/dev.csv")}
    boxes = {r["variant"]: r for r in read(R / "ocr/boxes_dev.csv")}
    rec = (
        "PP-OCRv6 Small Cyrillic"
        if "cyr_small" in ocr
        else "PP-OCRv6 Medium Cyrillic"
        if "cyr_medium" in ocr
        else "PP-OCRv5 ESlav"
    )
    y = paragraph(
        134,
        f"В локальной серии {len(ocr_rows)} конфигураций. В выбранной паре детектор PP-OCRv5 mobile работает с распознавателем {rec}. В контрольном опыте Paddle на GPU пропустил строку без ошибки. Paddle измерен на CPU, EasyOCR на GPU и CPU.",
    )
    y = title(y + 17, "Контрольные варианты на dev  ·  60 изображений")
    order = [
        ("v5_mobile_original_512_cpu", "v5 mobile · 512"),
        ("v5_mobile_contrast_512_cpu", "Контраст · 512"),
        ("v5_mobile_sharpen_512_cpu", "Резкость · 512"),
        ("v5_mobile_upscale_512_cpu", "Увеличение · 512"),
        ("v5_server_original_960_cpu", "v5 server · 960"),
        ("v6_tiny_original_512_cpu", "v6 tiny · 512"),
        ("v6_small_original_512_cpu", "v6 small · 512"),
        ("v6_medium_original_512_cpu", "v6 medium · 512"),
        ("easy_original_768_gpu", "EasyOCR · GPU"),
        ("easy_int8_original_768_cpu", "EasyOCR · CPU INT8"),
    ]
    order = (
        order[:8]
        + [
            ("v5_mobile_cyr_small_original_512_cpu", "v5 + v6 Cyr Small"),
            ("v5_mobile_cyr_medium_original_512_cpu", "v5 + v6 Cyr Medium"),
        ]
        + order[8:]
    )
    y = table(
        y,
        ["Вариант", "CER", "WER", "Пропуски", "Среднее, мс"],
        [
            [
                label,
                pc(ocr_rows[k]["cer"]),
                pc(ocr_rows[k]["wer"]),
                pc(boxes[k]["missed_rate"]),
                f(ocr_rows[k]["mean_ms"], 0),
            ]
            for k, label in order
        ],
        [X, 246, 322, 421, Y],
        selected=[i for i, o in enumerate(order) if o[0] == ocr],
        lower=range(1, 5),
        step=18,
    )
    y = paragraph(
        y,
        "CER и WER измерены по суммарному расстоянию редактирования символов и слов с учётом регистра. Вручную выделено 218 областей. Пропуск означает, что полигоны OCR покрыли менее 10% площади области. Для v5 на 512 пикселях предобработка не улучшила одновременно CER и WER. Время зависит от фоновой нагрузки.",
        10.7,
    )
    r = next(r for r in read(R / ("ocr/" + split + ".csv")) if r["variant"] == ocr)
    b = next(
        r for r in read(R / ("ocr/boxes_" + split + ".csv")) if r["variant"] == ocr
    )
    y = title(y + 18, "Проверка выбранного варианта  ·  " + split)
    y = paragraph(
        y,
        f"CER {pc(r['cer'])}, WER {pc(r['wer'])}. Геометрически пропущено {b['missed']} из {b['blocks']} областей. При отдельной проверке совпадения строк не восстановлено {r['missed']} блоков. Ложное обнаружение надписи встречается на {r['no_text_fp']} из {r['no_text_gt']} картинок без подписи.",
    )
    picture("y15", X, y + 6, 117, 111)
    paragraph(
        y + 29,
        "В чашке y15 отражён перевёрнутый текст. В исходном варианте v5 детектор пропустил эту надпись, поэтому в OCR не попал контраст между внешне бодрым утром и мрачной мыслью. Этот пример взят с dev.",
        10.8,
        X + 137,
        370,
    )
    from src.ocr_pages import matched

    matched(sys.modules[__name__], ocr)
    if final:
        from src.ocr_pages import heldout

        heldout(sys.modules[__name__], ocr)
    from src.benchmarks import add_pages, external
    from src.evidence import mteb
    from src.evidence import ocr as ocr_board

    add_pages(sys.modules[__name__], dev, model, key, vlm, weight)
    from src.local_pages import local

    local(sys.modules[__name__], dev, model, key, vlm, weight)
    start("Эксперименты", "Сколько стоит выигрыш в качестве")
    y = paragraph(
        136,
        f"На dev проверено {num(unique)} разных схем поиска. Из них {n_visual} используют прямой визуальный поиск. В каждой точке показаны среднее NDCG@10 по 240 запросам и сумма времени стадий индексации. Коричневая линия соединяет варианты, у которых нет одновременно более точного и быстрого конкурента.",
    )
    y = title(y + 17, "NDCG@10 на dev   ·   лучше выше и левее")
    y = scatter(y + 7, procedures)
    y = title(y, "Как меняется лидер при других лимитах на dev")
    # Descriptive sensitivity check over the original results. Only 1000 / 50
    # is the pre-test operating point, and none of these rows writes a profile.
    budgets = [(100, 10), (1000, 10), (1000, 50), (math.inf, math.inf)]
    names = {
        ("mistral", "mistral-image-448-1024"): "Mistral MM 1B · картинка",
        (
            "kasya16",
            "qwen3vl4_q4_balanced_cyr_small:mix40:dense",
        ): "Qwen3 4B + Kasya FP16",
        ("nf4", "qwen3vl4_q4_balanced_cyr_small:mix40:dense"): "Qwen3 4B + Giga NF4",
        ("nf4", "qwen35_2b_balanced_cyr_small:mix40:dense"): "Qwen3.5 2B + Giga NF4",
    }
    picks = []
    for image_ms, query_ms in budgets:
        pool = [
            a
            for a in procedures
            if float(a["index_ms"]) <= image_ms and float(a["p95_ms"]) <= query_ms
        ]
        a = max(pool, key=lambda a: float(a["quality"]))
        if (image_ms, query_ms) == (1000, 50):
            assert (a["model"], a["method"]) == (model, key)
        limit = (
            f"{num(image_ms)} / {query_ms}" if math.isfinite(image_ms) else "Без лимита"
        )
        picks.append(
            [
                limit,
                names[a["model"], a["method"]],
                f(a["quality"], 4),
                f(a["index_ms"], 1),
                f(a["p95_ms"], 1),
            ]
        )
    y = table(
        y,
        ["Лимиты, мс", "Лидер по среднему", "Среднее", "мс/кадр", "p95, мс"],
        picks,
        [X, 303, 391, 475, Y],
        selected=[2],
        higher=[2],
        lower=[3, 4],
        step=20,
    )
    y = paragraph(
        y,
        "Первый лимит относится к индексации мема, второй к p95 запроса. Для каждой пары показан максимум среднего Hit@5, MRR@10, NDCG@10 и Recall@10. Все три смеси используют 40% OCR Cyrillic Small и 60% описания. При лимите 10 мс на поиск Giga уступает место Kasya.",
        10.7,
    )
    paragraph(
        y + 8,
        "Для рабочего режима до test выбраны лимиты 1 000 и 50 мс. Остальные строки показывают чувствительность решения к бюджету. Поиск измерен после прогрева, по одному запросу. Время кодирования переиспользовано для методов одной модели. Загрузка весов исключена.",
        10.4,
        color=dim,
    )
    start("Поиск", "По надписям, описаниям и вместе")
    y = paragraph(
        135,
        f"Сравнение на {split}. Везде один кодировщик {MODELS[model]}. Пустой текст исключается из соответствующего канала. Если совпадений по словам нет, BM25 не дополняет список случайными ответами.",
    )
    variants = [ocr + ":" + m for m in ["raw", "norm", "lemma", "dense", "rrf"]] + [
        vlm + ":lemma",
        vlm + ":dense",
        vlm + ":all",
        key,
    ]
    labels = [
        "BM25 · исходный",
        "BM25 · нормализация",
        "BM25 · леммы",
        "Векторы OCR",
        "RRF · OCR",
        "BM25 · описания",
        "Векторы описаний",
        "RRF · 4 канала",
        "Смесь косинусов",
    ]
    y = compare(y + 12, [get(m) for m in variants], labels, [8])
    y = paragraph(
        y,
        "В BM25 исходный вариант сохраняет регистр. Нормализация применяет NFKC, нижний регистр, ё→е и свёртку пробелов. Лемматизатор меняет словарные русские слова. RRF суммирует 1/(10 + позиция) из первых 40 результатов каждого канала. Четыре канала — слова и векторы для OCR и описания.",
        10.6,
    )
    if final:
        detail = read(R / "test/breakdown.csv")
        y = title(y + 17, "Выбранная смесь по типам запросов")
        gr = {
            "text": "По надписи",
            "visual": "По сцене",
            "meaning": "По смыслу",
            "situation": "По ситуации",
            "without_text": "Без подписи",
        }
        entries = [r for r in detail if r["method"] == key and r["group"] in gr]
        y = table(
            y,
            ["Тип", "Запросы", "Hit@5", "MRR@10", "NDCG@10", "R@10", "Цель@5"],
            [
                [
                    gr[r["group"]],
                    r["n"],
                    *[
                        f(r[k])
                        for k in ["hit5", "mrr10", "ndcg10", "recall10", "target5"]
                    ],
                ]
                for r in entries
            ],
            [X, 208, 266, 335, 412, 474, Y],
            step=20,
        )
        worst = min(entries[:4], key=lambda r: float(r["ndcg10"]))
        paragraph(
            y,
            f"Минимальный NDCG@10 среди четырёх типов у группы «{gr[worst['group']]}». В смысловые включён второй запрос для мемов без подписи. Последняя строка пересекается с другими группами.",
            10.5,
            color=dim,
        )
    else:
        y = title(y + 17, "Ограничение промежуточного среза")
        paragraph(
            y,
            "Набор измерений пополняется при поступлении весов. Отложенные запросы не используются для выбора модели. После фиксации конфигурации будут измерены те же методы на test с разбивкой по типам запросов.",
            11,
        )
    if final:
        from src.final_pages import final_pages

        final_pages(sys.modules[__name__], model, key, vlm, test, dev)
    ocr_board(sys.modules[__name__])
    mteb(sys.modules[__name__])
    external(sys.modules[__name__])
    from src.vision_pages import qv_benchmark

    qv_benchmark(sys.modules[__name__])
    start("Источники   /   Воспроизводимость", "Как повторить проверку")
    y = paragraph(
        135,
        "Запуск из корня проекта описан в README.md. Код на Python 3.12. Окружения для Paddle, EasyOCR и llama.cpp разделены. Версии и хеши зафиксированы рядом с экспериментами. Итоговый индекс можно проверить независимо от разметки.",
    )
    y = title(y + 17, "Где лежат подтверждающие данные")
    for label, desc in [
        (
            "experiments/protocol.md",
            "Критерии отбора, определение релевантности и измерение времени.",
        ),
        (
            "data/queries.parquet  ·  data/qrels.parquet",
            "Запросы с разделением и полная матрица соответствий.",
        ),
        (
            "data/ocr_ground_truth_boxes.parquet",
            "Смысловые блоки с координатами и эталонной транскрипцией.",
        ),
        (
            "results/ocr/  ·  results/vlm/",
            "Выходы моделей, параметры запусков, ошибки и длительности.",
        ),
        (
            "results/" + split + "/",
            "comparison.csv, pool.parquet и ранжирования по моделям.",
        ),
    ]:
        text(X, y, label, 11, "M")
        y = paragraph(y + 16, desc, 10.4, color=dim) + 10
    y = title(y + 8, "Источники и условия использования")
    for label, url in [
        (
            "yaneivan/memes_caption · лицензия не указана",
            "https://huggingface.co/datasets/yaneivan/memes_caption",
        ),
        (
            "foldl/rumeme-desc · CC BY-SA 4.0, материал vk.com/textmeme",
            "https://huggingface.co/datasets/foldl/rumeme-desc",
        ),
        (
            "rusBEIR · рейтинг русскоязычного поиска",
            "https://huggingface.co/spaces/kaengreg/rusBEIR",
        ),
        (
            "OpenVLM · сравнительная таблица",
            "https://huggingface.co/spaces/opencompass/open_vlm_leaderboard",
        ),
        (
            "PaddlePaddle · сравнение детекторов",
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det",
        ),
        (
            "Qwen3-VL-4B-Instruct · карточка весов",
            "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct",
        ),
        ("Qwen3.5-2B · карточка весов", "https://huggingface.co/Qwen/Qwen3.5-2B"),
    ]:
        text(X, y, label, 10.6, "M", teal)
        c.linkURL(url, (X, H - y - 3, Y, H - y + 12), relative=0)
        y += 19
    paragraph(
        y + 8,
        "В выборке сохранены исходные изображения с привязкой к строкам набора. Примеры в отчёте приведены для локального разбора. Перед публикацией проверьте права на каждую иллюстрацию. Для адаптаций CC BY-SA нужны атрибуция, указание изменений и совместимая лицензия. Условия архива Drive отдельно не подтверждены.",
        10.5,
    )
    c.save()
    tmp.replace(path)
    print(path, page)


VLMS.update(
    {
        "qwen3vl4_q4_balanced_cyr_small": "Qwen3 4B · Cyr",
        "qwen35_2b_balanced_cyr_small": "Qwen3.5 2B · Cyr",
        "lfm3_2b_balanced_cyr_small": "LFM3 2B · Cyr",
    }
)
VLMS.update(
    {
        "qwen3vl4_q4_balanced_cyr_medium": "Qwen3 4B · Cyr M",
        "gemma4_e2b_balanced": "Gemma E2B · 512",
        "gemma4_e2b_balanced_cyr_small": "Gemma E2B · Cyr",
    }
)
if __name__ == "__main__":
    generate()
