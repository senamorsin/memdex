"""Printable PDF with a linked index. Run after atlas_components, atlas_http and atlas_data."""

import json
from pathlib import Path
import sys
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from experiments.atlas_data import read, write, http, OUT, METRICS
from src.profiles import source

DRAFT = "--draft" in sys.argv
W, H = 1200, 844
L = 36
R = W - L
WIDTH = R - L
INK = "#152941"
MID = "#465970"
DIM = "#53667C"
BLUE = "#124BA4"
TEAL = "#04594E"
LINE = "#D9E1E9"
BAND = "#EBF1F7"
ACCENT = "#254BDC"
SOFT = "#EFF4FF"
LIGHT = "#F7F9FC"
WHITE = "#FFFFFF"
GREEN = "#DFF4EA"
for fam, w in [("Body", "R"), ("Strong", "M"), ("Bold", "B")]:
    pdfmetrics.registerFont(
        TTFont(fam, "/usr/share/fonts/truetype/ubuntu/Ubuntu-" + w + ".ttf")
    )


def data(path):
    return json.loads(Path(path).read_text())


def num(x, d=4):
    if x is None or x == "":
        return "—"
    return f"{float(x):,.{d}f}".replace(",", " ").replace(".", ",")


def ms(x):
    if x is None or x == "":
        return "—"
    return num(x, 3 if float(x) < 1 else 2 if float(x) < 1000 else 1)


def pct(x):
    return num(float(x) * 100, 2)


def intnum(x):
    return num(x, 0)


def load_table(file):
    return [
        dict(
            (k, v if k in ("model", "method", "split") else float(v))
            for k, v in row.items()
        )
        for row in read(OUT / file)
    ]


def line(y, x=L, end=R, color=LINE, w=0.6):
    c.setLineWidth(w)
    c.setStrokeColor(HexColor(color))
    c.line(x, H - y, end, H - y)


def rect(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def text(x, y, s, size=11, font="Body", color=INK, align="left", maxw=None, link=None):
    s = str(s)
    w = pdfmetrics.stringWidth(s, font, size)
    if maxw and w > maxw:
        size *= maxw / w
        w = maxw
    if size < 8.15:
        raise ValueError(("too small", page, round(size, 1), s))
    start = x - (w if align == "right" else w / 2 if align == "center" else 0)
    if start < 15 or start + w > W - 15 or y > H - 10:
        raise ValueError((page, y, s))
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    c.drawString(start, H - y, s)
    if link:
        c.linkRect(
            "",
            link,
            Rect=(start - 1, H - y - 3, start + w + 1, H - y + size),
            thickness=0,
        )


def para(x, y, s, maxw=WIDTH, size=12, leading=17, color=MID, font="Body"):
    for row in simpleSplit(s, font, size, maxw):
        text(x, y, row, size, font, color)
        y += leading
    return y


def heading(y, title):
    text(L, y, title, 16.3, "Strong", INK)
    return y + 13


def start(title, section, slug, subtitle="", outline=None, parent=False):
    global page
    if page:
        c.showPage()
    page += 1
    c.bookmarkPage(slug)
    if outline is not False:
        c.addOutlineEntry(outline or title, slug, 1 if parent else 0, closed=True)
    rect(L, 21, 6, 15, ACCENT)
    rect(L + 9, 26, 6, 10, ACCENT)
    rect(L + 18, 18, 6, 18, ACCENT)
    text(L + 32, 36, "memdex", 20, "Bold", INK)
    text(L + 149, 34, section.upper(), 10, "Strong", DIM)
    text(R - 121, 33, "Указатель", 11, "Strong", BLUE, "right", link="contents")
    text(R, 33, "Обозначения", 11, "Strong", BLUE, "right", link="guide")
    line(48, color="#ADBCCE")
    text(L, 83, title, 28, "Bold", INK, maxw=WIDTH)
    if subtitle:
        text(L, 106, subtitle, 12.2, "Body", MID, maxw=WIDTH)
    line(808, color="#B5C4D5")
    text(L, 828, "MEMDEX     /     ВАЛИДАЦИЯ     /     18.12.2026", 9.4, "Strong", DIM)
    text(
        W / 2,
        828,
        "100 мемов      ·      240 запросов dev      ·      160 запросов test",
        10,
        "Body",
        DIM,
        "center",
    )
    text(R, 828, f"{page:02}", 12, "Strong", BLUE, "right")


def hcols(head, widths, y=123, left=1, size=10.4, hi=(), height=26):
    assert len(head) == len(widths)
    scale = WIDTH / sum(widths)
    xs = np.cumsum([0] + [v * scale for v in widths]) + L
    rect(L, y, WIDTH, height, BAND)
    for i, label in enumerate(head):
        if i in hi:
            rect(xs[i], y, xs[i + 1] - xs[i], height, "#DDE9FF")
        isleft = i < left
        text(
            xs[i] + 6 if isleft else xs[i + 1] - 6,
            y + height / 2 + size * 0.35,
            label,
            size,
            "Strong",
            BLUE if i in hi else MID,
            "left" if isleft else "right",
            xs[i + 1] - xs[i] - 11,
        )
    return xs, y + height


def table(
    head,
    widths,
    rows,
    y=123,
    left=1,
    rowh=23,
    size=11.4,
    hi=(),
    links=None,
    best=None,
    bold0=True,
    seps=(),
    header=10.5,
):
    xs, y = hcols(head, widths, y, left, header, hi)
    for j, row in enumerate(rows):
        if j in seps:
            line(y, color="#93A8C3", w=1.1)
        if len(row) != len(head):
            raise ValueError(("length", page, row))
        for i, s in enumerate(row):
            a, b = xs[i : i + 2]
            winner = best and (j, i) in best
            if winner:
                rect(a, y, b - a, rowh, GREEN)
            elif i in hi:
                rect(a, y, b - a, rowh, SOFT)
            target = links[j] if links and i == 0 else None
            color = (
                TEAL
                if winner
                else BLUE
                if target or i in hi
                else (INK if i != 0 or bold0 else MID)
            )
            font = "Strong" if (i == 0 and bold0) or i in hi or winner else "Body"
            text(
                a + 6 if i < left else b - 6,
                y + rowh * 0.5 + size * 0.345,
                s,
                size,
                font,
                color,
                "left" if i < left else "right",
                b - a - 11,
                target,
            )
        y += rowh
        line(y)
    if y > 799:
        raise ValueError(("table overflow", page, y))
    return y


MODEL = {
    "nf4": "Giga-Embeddings-instruct 3,45B · NF4",
    "kasya16": "Kasya-embed-150M · FP16",
    "kasya": "Kasya-embed-150M · ONNX W8A32",
    "arctic": "Arctic Embed L v2.0 · ONNX INT8",
    "bge": "BGE-M3 · FP16",
    "bge8": "BGE-M3 · INT8",
    "bgecpu": "BGE-M3 · FP32",
    "giga": "Giga-Embeddings-instruct 480M · BF16",
    "mini": "ruBERT Mini FRIDA · FP16",
    "e5": "multilingual-e5-small · ONNX QINT8",
    "qv": "Qwen3-VL-Embedding-2B · BF16",
    "mistral": "Mistral-Multimodal-Embed-1B · BF16",
    "bm25s": "BM25s",
}
ORDER = [
    "nf4",
    "giga",
    "bge",
    "bgecpu",
    "bge8",
    "arctic",
    "e5",
    "kasya16",
    "kasya",
    "mini",
    "qv",
]
CPU = {"arctic", "bgecpu", "bge8", "e5", "kasya", "bm25s"}
SHORT = {
    "qv": "Qwen3-VL 2B",
    "mistral": "Mistral MM 1B",
    "bge": "BGE-M3",
    "nf4": "Giga NF4",
    "bm25s": "BM25",
}


def device(m):
    return "CPU" if m in CPU else "GPU"


def key(r):
    return r["model"], r["method"]


def direct(k):
    return k[1].startswith(("visual-", "mistral-"))


def getid(name):
    return LABEL.get(name, "—")


def code(key):
    m, z = key
    if direct(key):
        _, kind, side, dim = z.split("-")
        return {
            "image": "Картинка",
            "joint": "Вместе",
            "mix20": "OCR 20%",
            "mix40": "OCR 40%",
        }[kind] + f" · {side} / {dim}"
    variant, mode, *_ = z.split(":")
    label = {
        "dense": "Вектор",
        "raw": "Исходный",
        "norm": "Норм.",
        "lemma": "Леммы",
        "rrf": "RRF",
        "all": "RRF × 4",
        "hybrid": "Гибрид",
    }.get(mode)
    if mode.startswith("mix"):
        label = "OCR " + mode[3:] + "%"
    return getid(variant) + " · " + label


def short_ocr(r):
    v = r["variant"]
    if v.startswith("easy"):
        return "EasyOCR · " + ("INT8" if "int8" in v else "FP32") + " · 768"
    t = v.split("_")
    typ = (
        t[0]
        + " "
        + {"mobile": "Mob", "small": "S", "medium": "M", "server": "Srv", "tiny": "T"}[
            t[1]
        ]
    )
    recog = "Cyr " + t[3][0].upper() if "cyr" in t else "Eslav"
    if "int8" in t:
        recog += " Q8"
    if "dynamic" in t:
        recog += " D8"
    extra = {
        "contrast": " CLAHE",
        "sharpen": " резк.",
        "upscale": " ×1,5",
        "original": "",
    }[r["preprocess"]]
    return f"{typ} / {recog} / {r['side']}" + extra


def short_variant(k):
    if direct(k):
        _, mode, _, _ = k[1].split("-")
        return ("Mistral" if k[0] == "mistral" else "Qwen3-VL") + (
            " · " + getid("v5_mobile_cyr_small_original_512_cpu")
            if mode != "image"
            else " · без OCR"
        )
    v = k[1].split(":")[0]
    if v in OCR:
        return short_ocr(OCR[v])
    o = VLM[v]
    model = (
        "Qwen3.5 2B" if "qwen35" in v else ("LFM3 2B" if "lfm3" in v else "Qwen3 4B")
    )
    extra = " + " + getid(o["ocr_variant"]) if o["ocr_variant"] else " без OCR"
    if (
        not o["ocr_variant"]
        and ":" in k[1]
        and k[1].split(":")[1] in ("mix20", "mix40", "mix60", "hybrid", "all")
    ):
        extra = " / " + getid(source(v))
    return model + extra


def init():
    global D, Q, RR, HTTP, COMP, OCR, VLM, LABEL, ENC, REG, GROUPS, CHAPTER, page
    page = 0
    COMP = data(OUT / "components.json")
    OCR = {x["variant"]: x for x in COMP["ocr"]}
    VLM = {x["variant"]: x for x in COMP["vlm"]}
    LABEL = {
        k: f"{p}{i:02}"
        for p, items in [("O", OCR), ("V", VLM)]
        for i, k in enumerate(sorted(items), 1)
    }
    ENC = data("experiments/encoders.json")["models"]
    D = {s: {} for s in ("dev", "test")}
    for r in load_table("offline.csv"):
        D[r["split"]][key(r)] = r
    Q = list(D["dev"])
    RR = load_table("rerank.csv")
    HTTP = http(DRAFT)
    assert len(Q) == 1457 and set(Q) == D["test"].keys()
    groups = [
        (
            "direct",
            "Прямой поиск по картинке",
            "27 вариантов",
            [
                sorted(
                    [k for k in Q if direct(k)],
                    key=lambda k: (k[0], k[1].split("-")[2], k[1].split("-")[1], k[1]),
                )
            ],
        )
    ]
    modes = ["raw", "norm", "lemma"]
    groups.append(
        (
            "bm25s",
            "BM25s",
            "88 вариантов",
            [[("bm25s", v + ":" + m) for v in sorted(OCR)] for m in modes]
            + [[("bm25s", v + ":lemma") for v in sorted(VLM)]],
        )
    )
    for model in ORDER:
        chunks = [[(model, v + ":" + m) for v in sorted(OCR)] for m in ("dense", "rrf")]
        for choices in [("dense", "rrf"), ("hybrid", "all")]:
            chunks.append([(model, v + ":" + m) for v in sorted(VLM) for m in choices])
        chunks.extend(
            [
                [
                    (model, v + ":mix" + str(p) + ":dense")
                    for v in sorted(VLM)[a:b]
                    for p in (20, 40, 60)
                ]
                for a, b in ((0, 5), (5, 10))
            ]
        )
        groups.append((model, MODEL[model], device(model), chunks))
    REG = {}
    CHAPTER = {}
    GROUPS = groups
    start_no = 13
    for m, _, _, chunks in groups:
        CHAPTER[m] = (start_no, start_no + len(chunks) - 1)
        for i, ch in enumerate(chunks):
            for k in ch:
                assert k not in REG
                REG[k] = (f"{m}{i + 1}", start_no + i)
        start_no += len(chunks)
    assert set(REG) == set(Q)


def actual(k, field="http_mean"):
    return HTTP.get(k, {}).get(field)


def top_for_models():
    out = {}
    for k in Q:
        out.setdefault((k[0], direct(k)), k)
    return list(out.values())


def best_cells(rows, cols, low=()):
    best = set()
    for i in cols:
        values = [
            float(row[i].replace(" ", "").replace(",", ".")) if row[i] != "—" else None
            for row in rows
        ]
        numbers = [x for x in values if x is not None]
        if not numbers:
            continue
        choice = (min if i in low else max)(numbers)
        best.update((j, i) for j, x in enumerate(values) if x == choice)
    return best


def label_model(k):
    if k[0] == "qv":
        return "Qwen3-VL-Embedding-2B / " + ("кадр" if direct(k) else "текст")
    return MODEL[k[0]]


def front():
    start(
        "Модели поиска и время ответа",
        "Результаты эксперимента     /     1 457 вариантов поиска и 12 настроек реранкера",
        "intro",
        "Для каждого метода показан лидер по Q на dev. № dev относится к первому этапу. Для основного режима № 3 приведены обе версии. Столбцы от Q test до «Цель@5» относятся к test.",
    )
    selected = data("experiments/frozen.json")["production"]
    main = selected["model"], selected["vlm"] + ":" + selected["method"] + ":dense"
    assert main == Q[2]
    ks = sorted(set(top_for_models() + [main]), key=Q.index)
    body = []
    links = []
    edge_dev = max(
        (r for r in RR if r["split"] == "dev" and r["depth"]),
        key=lambda r: r["quality"],
    )
    edge_test = next(r for r in RR if r["split"] == "test" and key(r) == key(edge_dev))
    assert edge_dev["quality"] > D["dev"][Q[0]]["quality"] and edge_dev[
        "method"
    ].startswith(main[1] + ":edge:")
    for k in [key(edge_dev)] + ks:
        if k == key(edge_dev):
            dev, t = edge_dev, edge_test
            body.append(
                [
                    "Giga 3,45B NF4 + Edge INT8",
                    "V08 · OCR 40% + Edge",
                    "Оба",
                    "3 +",
                    num(dev["quality"]),
                    *[
                        num(t[v])
                        for v in [
                            "quality",
                            "hit5",
                            "mrr10",
                            "ndcg10",
                            "recall10",
                            "target5",
                        ]
                    ],
                    ms(actual(k)),
                    ms(actual(k, "http_p95")),
                    ms(dev["index_ms"]),
                ]
            )
            links.append("edge")
            continue
        dev, t = D["dev"][k], D["test"][k]
        links.append(REG[k][0])
        body.append(
            [
                "Giga 3,45B NF4 · основной режим" if k == main else label_model(k),
                code(k),
                device(k[0]),
                str(int(dev["position"])),
                num(dev["quality"]),
                *[
                    num(t[v])
                    for v in [
                        "quality",
                        "hit5",
                        "mrr10",
                        "ndcg10",
                        "recall10",
                        "target5",
                    ]
                ],
                ms(actual(k)),
                ms(actual(k, "http_p95")),
                ms(dev["index_ms"]),
            ]
        )
    y = table(
        [
            "Модель или метод",
            "Вариант",
            "Где",
            "№ dev",
            "Q dev",
            "Q test",
            "Hit@5",
            "MRR@10",
            "NDCG@10",
            "R@10",
            "Цель@5",
            "HTTP ср.",
            "HTTP p95",
            "Индекс",
        ],
        [227, 149, 38, 47, 63, 61, 60, 61, 67, 61, 61, 67, 68, 67],
        body,
        127,
        3,
        24.5,
        11.4,
        (11,),
        links,
        best_cells(body, list(range(4, 14)), [11, 12, 13]),
    )
    y = para(
        L,
        y + 21,
        "Зелёным отмечены лучшие значения с учётом округления среди этих строк. Синие названия открывают детали. Время дано в мс за запрос, «Индекс» — в мс за мем.",
        size=11.2,
    )
    y = heading(y + 25, "Что входит в полное время")
    y = para(
        L,
        y + 9,
        "HTTP ср. — среднее от отправки текста локальному API до получения всего JSON с результатами. Включены подготовка запроса, эмбеддинг для векторных методов, ранжирование и передача ответа. Сами изображения загружаются отдельно. Все варианты получили одни и те же 16 запросов dev.",
        size=13.2,
        leading=19,
    )
    y = heading(y + 21, "Как выбрать режим")
    y = para(
        L,
        y + 8,
        "На dev по Q лидирует Giga NF4 с Edge, без реранкера — Giga NF4 с описаниями Qwen3.5-2B. Для рабочего режима выбрали Qwen3-VL-4B с Giga NF4 при лимитах 1 с на индексацию мема и 50 мс на ядро поиска по p95. Mistral лидирует в прямом поиске по картинке.",
        size=13.2,
        leading=19,
    )
    assert y <= 791
    for x, label, slug in [
        (L, "02    Общий рейтинг", "top"),
        (L + 230, "03    Реранкер", "edge"),
        (L + 436, "04    Проверка API", "http"),
        (L + 670, "05    Все таблицы", "contents"),
        (L + 919, "06    Словарь метрик", "guide"),
    ]:
        text(x, 791, label, 12.2, "Strong", BLUE, link=slug)


def top_page():
    start(
        "Первые 20 вариантов без реранкера",
        "Качество     /     Ранжирование по dev",
        "top",
        "В рейтинге 1 457 вариантов первого этапа без квот по семейству. Порядок определён на 240 запросах dev. Q test рассчитано на 160 отложенных запросах. Реранкер приведён на стр. 3.",
    )
    ks = Q[:20]
    rows = []
    for k in ks:
        a, b = D["dev"][k], D["test"][k]
        rows.append(
            [
                str(int(a["position"])),
                SHORT.get(k[0], MODEL[k[0]]),
                short_variant(k),
                code(k) if not direct(k) else "Кадр 448",
                *[
                    num(a[v])
                    for v in ("quality", "hit5", "mrr10", "ndcg10", "recall10")
                ],
                num(b["quality"]),
                ms(actual(k)),
                ms(a["p95_ms"]),
                ms(a["index_ms"]),
            ]
        )
    y = table(
        [
            "№",
            "Кодировщик",
            "Источник признаков",
            "Режим",
            "Q dev",
            "Hit@5",
            "MRR@10",
            "NDCG@10",
            "R@10",
            "Q test",
            "HTTP ср.",
            "p95 ядра",
            "Индекс",
        ],
        [33, 196, 135, 110, 62, 63, 68, 70, 64, 61, 70, 72, 70],
        rows,
        124,
        4,
        24,
        11.65,
        (10,),
        [REG[k][0] for k in ks],
        best_cells(rows, range(4, 13), [10, 11, 12]),
    )
    y = para(
        L,
        y + 24,
        "Зелёным отмечены лучшие значения в каждом числовом столбце среди этих 20 строк, включая равенство после округления. Среднее Q объединяет Hit@5, MRR@10, NDCG@10 и Recall@10 с одинаковым весом.",
        size=12.4,
        leading=18,
    )
    y = para(
        L,
        y + 8,
        "Код V обозначает вариант генерации описания, O — вариант распознавания надписи. В столбце «Режим» указан вес надписи. Например, V04 с OCR 40% даёт 60% веса описанию Qwen3.5-2B и 40% надписи.",
        size=12.4,
        leading=18,
    )
    y = para(
        L,
        y + 8,
        "HTTP ср. дано в миллисекундах за запрос. p95 ядра относится к поиску без HTTP на dev. Индекс — суммарное время подготовки одного мема в миллисекундах. Синие номера открывают соответствующие таблицы.",
        size=12.4,
        leading=18,
    )
    assert y < 806


def edge_page():
    start(
        "Один реранкер, две базы и 12 настроек",
        "Второй этап поиска     /     ru-reranker-edge-150m",
        "edge",
        "sshalimov04/ru-reranker-edge-150m · ONNX INT8 · CPU · 4 потока · до 128 токенов на пару. На test проверили только выбранную на dev настройку и её базу.",
    )
    body = []
    for r in RR:
        label = "BGE-M3" if r["model"] == "bge" else "Giga NF4"
        row = [
            label,
            r["split"],
            str(int(r["depth"])) if r["depth"] else "База",
            num(r["weight"], 2) if r["depth"] else "—",
        ]
        row += [num(r[v]) for v in ["quality"] + METRICS]
        row += [
            ms(r[v])
            for v in (
                "query_mean_ms",
                "p50_ms",
                "p95_ms",
                "rerank_query_mean_ms",
                "rerank_p50_ms",
                "rerank_p95_ms",
            )
        ]
        row += [ms(actual(key(r))) if r["split"] == "dev" else "—"]
        body.append(row)
    heads = [
        "База",
        "Часть",
        "Канд.",
        "Вес",
        "Q",
        "H1",
        "H5",
        "MRR",
        "NDCG",
        "R10",
        "MAP",
        "T5",
        "T10",
        "T-MRR",
        "Ядро ср.",
        "p50",
        "p95",
        "Edge ср.",
        "p50",
        "p95",
        "HTTP ср.",
    ]
    wins = set()
    for a, b in [(0, 7), (7, 14), (14, 16)]:
        wins |= {(a + i, j) for i, j in best_cells(body[a:b], range(4, 14))}
    y = table(
        heads,
        [71, 44, 40, 38] + [50] * 10 + [58, 53, 55, 59, 53, 56, 61],
        body,
        123,
        2,
        24,
        10.45,
        (20,),
        best=wins,
        seps=(7, 14),
        header=9.6,
    )
    y = para(
        L,
        y + 23,
        "Зелёным отмечены лучшие значения качества в каждой группе. Ядро включает оба этапа. Edge показывает только второй. Все времена в мс. Среднее HTTP измерено на dev один раз для каждого варианта. Прочерк в строках test означает, что повторного замера HTTP на test не было.",
        size=11.6,
    )
    y = heading(y + 20, "Что проверяли")
    y = para(
        L,
        y + 8,
        "На первом этапе обе базы используют 40% OCR и 60% описания Qwen3-VL-4B Q4. Для BGE-M3 применялись O11 и V06, для Giga NF4 — O08 и V08. Edge оценивает пары «запрос — мем» для первых 10 или 20 ответов. Вес применяется к стандартизованным оценкам. При весе 1,00 порядок полностью определяет Edge.",
        size=12.2,
        leading=17,
    )
    y = heading(y + 18, "Что изменилось на test")
    x, z = RR[-2:]
    assert (
        x["split"] == z["split"] == "test"
        and not x["depth"]
        and z["weight"] == 0.25
        and z["depth"] == 20
    )
    y = para(
        L,
        y + 8,
        f"У Giga NF4 с 20 кандидатами и весом Edge 0,25 показатель NDCG@10 вырос с {num(x['ndcg10'])} до {num(z['ndcg10'])}. В первую пятёрку попал подходящий мем для 135 запросов вместо 134 из 160. Среднее время поиска без HTTP выросло с {ms(x['query_mean_ms'])} до {ms(z['query_mean_ms'])} мс. Другие реранкеры были изучены по внешним таблицам, локального сравнения нескольких моделей пока нет.",
        size=12.2,
        leading=17,
    )
    interval = next(
        x
        for x in read("results/test/intervals.csv")
        if x["method"].endswith(":edge") and x["metric"] == "ndcg10"
    )
    if actual(key(z)):
        y = para(
            L,
            y + 9,
            f"Среднее полного ответа по 16 запросам dev выросло с {ms(actual(key(x)))} до {ms(actual(key(z)))} мс, в {num(actual(key(z)) / actual(key(x)), 1)} раза. Для прироста NDCG@10 на test парный 95%-й интервал составляет от +{num(interval['delta_lo'])} до +{num(interval['delta_hi'])}. В расчёт вошли 40 исходных мемов.",
            size=12.2,
            leading=17,
        )
    assert y < 808


def live_page():
    start(
        "От отправки запроса до готового списка",
        "Задержка     /     Прямое измерение",
        "http",
        "Отдельная контрольная серия на восьми режимах исходного API. Один клиент, 80 запросов dev на режим, прогретая модель и те же 100 изображений.",
    )
    samples = data("results/validation/api_samples.json")
    names = {
        "auto": "Общий поиск · Giga NF4",
        "bm25": "BM25 · надписи",
        "ocr": "Векторы надписей",
        "desc": "Векторы описаний",
        "rrf": "RRF · надписи",
        "vision": "Qwen3-VL · прямой",
        "mistral": "Mistral · прямой",
        "rerank": "Общий + Edge",
    }

    def stats(x, k):
        vals = [r[k] for r in x]
        assert len(vals) == 80
        return [ms(z) for z in [np.mean(vals), *np.percentile(vals, [50, 95, 99])]]

    rows = []
    for m, title in names.items():
        subset = [s for s in samples if s["mode"] == m]
        rows.append([title, m, *stats(subset, "engine_ms"), *stats(subset, "http_ms")])
    y = table(
        [
            "Режим",
            "API",
            "Ядро ср.",
            "p50",
            "p95",
            "p99",
            "HTTP ср.",
            "p50",
            "p95",
            "p99",
        ],
        [225, 105, 106, 82, 82, 82, 110, 82, 82, 82],
        rows,
        rowh=26,
        size=12.2,
        left=2,
        hi=(6,),
    )
    y = para(
        L,
        y + 22,
        "Эти 640 измерений сделаны ранее на локальном API с индексом валидации. Время HTTP включает получение JSON. Ядро возвращает список ID. На проверенных запросах порядок всех 640 списков совпал с исходной оценкой.",
        size=12.4,
        leading=18,
    )
    y = heading(y + 21, "Основная серия для всех конфигураций")
    n = sum(v["http_n"] for v in HTTP.values())
    diff = sum(v["different_lists"] for v in HTTP.values())
    y = para(
        L,
        y + 8,
        f"Каждый из 1 457 вариантов поиска и 12 вариантов с Edge получил один и тот же набор из 16 запросов dev. Взято по четыре запроса разной длины на надпись, сцену, смысл и ситуацию. Получено {intnum(n)} ответов. Из них {intnum(n - diff)} совпали по ID и порядку с сохранённой выдачей. Эталонные метрики не пересчитывались по этим 16 запросам.",
        size=12.4,
        leading=18,
    )
    y = para(
        L,
        y + 7,
        "Для проверки использован отдельный локальный FastAPI с теми же индексами валидации, алгоритмами и форматом карточек. В векторных методах каждый текст кодируется заново по одному. Учитывается весь ответ HTTP вплоть до последнего байта. Разбор JSON клиентом, отрисовка и загрузка изображений исключены. Ноутбук работал от батареи. Нагрузка и режим питания могут влиять на время. При 16 наблюдениях p95 чувствителен к отдельным задержкам.",
        size=12.4,
        leading=18,
    )
    y = heading(y + 20, "Как влияет смена режима")
    cold = data("results/validation/api_switch.json")
    y = para(
        L,
        y + 8,
        f"В контрольной серии единственный переход с общего поиска на Mistral занял {num(cold['mistral_ms'] / 1000, 2)} с, обратно — {num(cold['mistral_to_auto_ms'] / 1000, 2)} с. На Qwen3-VL-Embedding-2B переход занял {num(cold['vision_ms'] / 1000, 2)} с, обратно — {num(cold['vision_to_auto_ms'] / 1000, 2)} с. Время загрузки весов не входит в средние прогретых запросов.",
        size=12.4,
        leading=18,
    )
    cpu = data("results/validation/api_cpu_auto_during_index.json")["samples"]
    y = para(
        L,
        y + 8,
        f"Отдельно общий поиск на CPU во время индексации занял в среднем {stats(cpu, 'http_ms')[0]} мс по HTTP на 80 запросах. Задержка поиска по полному каталогу из 26 795 изображений не измерялась.",
        size=12.4,
        leading=18,
    )
    assert y < 808


def contents():
    start(
        "Указатель полных таблиц",
        "Навигация",
        "contents",
        "Нажмите на название, чтобы перейти к разделу. В колонке «Строк» указан состав методов. У каждого есть отдельные результаты на dev и test.",
    )
    links = []
    body = []
    for m, title, dev, chunks in GROUPS:
        links.append(m + "1")
        p, q = CHAPTER[m]
        if m == "direct":
            label = "Картинка · Qwen и Mistral"
            name = "Qwen3-VL-Embedding-2B и mistralai/Mistral-Multimodal-Embed-1B"
            spec = "BF16"
            dim = "1 024 / 2 048"
        elif m == "bm25s":
            label = "Поиск по словам"
            name = "BM25s · исходные токены, нормализация и леммы"
            spec = "BM25"
            dim = "—"
        else:
            label = MODEL[m].split(" · ")[0]
            d = ENC[m]
            name = d["repo"]
            spec = d["precision"]
            dim = intnum(d["dimension"])
        body.append(
            [
                label,
                name,
                spec,
                device(m),
                dim,
                str(sum(len(a) for a in chunks)),
                str(p) if p == q else f"{p}–{q}",
            ]
        )
    y = table(
        [
            "Метод",
            "Модель или источник",
            "Точность",
            "Где",
            "Размерность",
            "Строк",
            "Страницы",
        ],
        [230, 387, 152, 55, 115, 74, 89],
        body,
        123,
        4,
        25,
        11.65,
        links=links,
    )
    y = heading(y + 37, "Разделы в начале документа")
    rowset = [
        ("Обзор моделей", "intro", "01"),
        ("Общий рейтинг dev", "top", "02"),
        ("Реранкер Edge", "edge", "03"),
        ("Задержки API", "http", "04"),
        ("Показатели и методика", "guide", "06"),
        ("Все варианты OCR", "ocr", "07"),
        ("Качество OCR на dev и test", "ocrdev", "08–09"),
        ("Подготовка описаний VLM", "vlm", "10"),
        ("Поля JSON и смысл шуток", "vlm2", "11"),
        ("Дополнительные прогоны", "extra", "12"),
    ]
    for j, (label, slug, p) in enumerate(rowset):
        a, b = divmod(j, 5)
        x = L + 580 * a
        text(x, y + 15 + b * 24, p, 11.7, "Strong", DIM)
        text(x + 57, y + 15 + b * 24, label, 12.6, "Strong", BLUE, link=slug)
    y = para(
        L,
        y + 149,
        "В полной таблице каждого текстового кодировщика идут два раздела надписей, два раздела описаний и две серии смесей. Прямой визуальный поиск и BM25 собраны отдельно. Повторные запуски BM25 с разными загруженными кодировщиками сведены к одной строке на метод.",
        size=12.3,
        leading=18,
    )
    y = para(
        L,
        y + 5,
        "К этому PDF прикреплены исходные таблицы CSV и сведения о компонентах в JSON. В PDF-программах с поддержкой вложений их можно открыть через панель «Вложения». Все основные показатели напечатаны и на страницах документа.",
        size=12.3,
        leading=18,
    )
    assert y < 806


def guide():
    start(
        "Как читать таблицы",
        "Справка     /     Протокол Memdex",
        "guide",
        "Качество измерено по ранее сохранённой выдаче. Все 100 изображений доступны в индексе. По исходным мемам в dev попали 60 изображений, в test — 40.",
    )
    groups = [
        [
            (
                "Q и колонка № dev",
                "Q — среднее четырёх показателей с одинаковым весом. Используются Hit@5, MRR@10, NDCG@10 и Recall@10. Номер указывает позицию в исходном CSV по убыванию Q dev. При равенстве сохраняется порядок строк.",
            ),
            (
                "H1, H5 и MRR",
                "Hit@1 и Hit@5 — доля запросов с подходящим мемом на первом месте или в пятёрке. MRR@10 усредняет обратный ранг первого подходящего ответа. Если его нет в первой десятке, запрос получает ноль.",
            ),
            (
                "NDCG, R10 и MAP",
                "NDCG@10 учитывает порядок и градации релевантности с весами 0, 1, 3. R10 — Recall@10 по всем известным релевантным ответам. MAP@10 усредняет точность на позициях подходящих ответов с делителем min(10, число релевантных).",
            ),
            (
                "T5, T10 и T-MRR",
                "Попадание исходного мема в пятёрку и десятку и его средний обратный ранг в десятке. Для обычных показателей учитываются все подходящие ответы с оценкой 1 или 2. Для T-метрик подходит только исходное изображение.",
            ),
            (
                "Разметка и неопределённость",
                "60 мемов yaneivan и 40 foldl. Из них 15 без авторской надписи. ИИ оценил все 40 000 пар «запрос — мем» без независимой проверки людьми. В intervals.csv указаны 95%-е интервалы на test по 10 000 повторным выборкам из 40 мемов.",
            ),
        ],
        [
            (
                "HTTP ср., p50 и p95",
                "Среднее арифметическое, медиана и 95-й процентиль полных ответов. Один общий замер на 16 запросах dev у каждой пары строк. Меньше — быстрее. Для BM25 выдача может быть короче десяти результатов.",
            ),
            (
                "Ядро и индекс",
                "Время ядра в мс — сумма этапов внутри поискового алгоритма. В исходной сетке кодирование замерялось один раз на запрос и модель. Индекс — суммарная стоимость этапов подготовки одного мема, включая нужные OCR и VLM. В таблицах дан замер dev для всех 100 изображений.",
            ),
            (
                "O01–O26 и V01–V10",
                "O обозначает распознавание текста, V — генерацию описания. В профиль описания входят caption, meaning, use_cases и tags. Пустой текст не получает вектор. Эталонные транскрипции и синтетические запросы в выдачу не входят.",
            ),
            (
                "Вектор, смесь и RRF",
                "Векторный поиск использует скалярное произведение нормированных векторов. В смеси указан вес надписи. Если её нет, берётся полное сходство с описанием. RRF суммирует 1 / (10 + ранг) по первым 40 ответам каждого канала.",
            ),
            (
                "Среда эксперимента",
                "Ryzen 7 260, RTX 5060 Laptop 8 ГБ, 32 ГБ RAM, Ubuntu 24.04. Прогрев и смена моделей вынесены за пределы среднего. Нагрузка и режим питания ноутбука влияют на задержку. Качество и время на полном индексе из этих результатов не следуют.",
            ),
        ],
    ]
    for col, group in enumerate(groups):
        x = L + col * 582
        for i, (name, desc) in enumerate(group):
            y = 135 + i * 134
            line(y, x, x + 543)
            text(x, y + 24, name, 15.4, "Strong", BLUE)
            end = para(x, y + 47, desc, 535, 12.55, 17.1)
            assert end < y + 146, (name, end - y)


def ocr_page():
    start(
        "Все 26 вариантов OCR",
        "Компоненты     /     Распознавание текста",
        "ocr",
        "Детектор находит области текста, распознаватель читает надписи. Для каждого варианта обработаны одни и те же 100 мемов. Время дано на одно изображение.",
    )
    body = []
    for k in sorted(OCR):
        a = OCR[k]
        b = a["all100"]
        rec = a["recognizer"].replace("_dynamic", "").replace("_int8", "")
        mode = {
            "original": "Оригинал",
            "contrast": "CLAHE",
            "sharpen": "Резкость",
            "upscale": "×1,5",
        }[a["preprocess"]]
        body.append(
            [
                getid(k),
                a["detector"],
                rec,
                a["quantization"],
                a["device"].upper(),
                mode,
                str(a["side"]),
                str(b["ok"]),
                str(b["no_text"]),
                str(b["error"]),
                num(b["mean_confidence_ok"], 3),
                ms(b["mean_ms"]),
                ms(b["median_ms"]),
                ms(b["p95_ms"]),
            ]
        )
    y = table(
        [
            "Код",
            "Детектор",
            "Распознаватель",
            "Формат",
            "Где",
            "Снимок",
            "px",
            "OK",
            "Пусто",
            "Сбой",
            "Conf.",
            "Ср., мс",
            "p50",
            "p95",
        ],
        [42, 153, 222, 128, 45, 77, 43, 43, 44, 41, 54, 64, 62, 64],
        body,
        123,
        6,
        21,
        10.65,
        hi=(11,),
        header=10.1,
    )
    y = para(
        L,
        y + 20,
        "OK — есть распознанный текст. «Пусто» означает отсутствие результата без ошибки. Conf. усредняет уверенность по изображениям, на которых найден текст. Показатель не калиброван между моделями. px указывает предел стороны.",
        size=11.4,
        leading=16,
    )
    y = para(
        L,
        y + 5,
        "EasyOCR использует PyTorch. У PaddleOCR детекция работает через PaddlePaddle, а варианты Cyrillic используют распознавание ONNX. Повторные контролируемые серии приведены на странице 12. Точные репозитории и версии сохранены в components.json.",
        size=11.4,
        leading=16,
    )
    assert y < 806


def ocr_split(split):
    n, b = ("60", "118") if split == "dev" else ("40", "100")
    start(
        "Качество OCR на " + split,
        "Компоненты     /     Распознавание текста",
        "ocr" + split,
        f"{n} мемов и {b} эталонных блоков. Ошибки OCR и доли блоков указаны в процентах. Для времени использованы мс на изображение. Коды ведут к списку моделей.",
    )
    body = []
    for k in sorted(OCR):
        r = OCR[k]
        a = r[split]
        sp = r["boxes_" + split]
        body.append(
            [
                getid(k),
                short_ocr(r),
                *[pct(a[z]) for z in ("cer", "wer", "folded_cer", "folded_wer")],
                str(a["no_text_gt"]),
                str(a["no_text_fp"]),
                str(a["missed_images"]),
                str(a["errors"]),
                str(a["missed"]),
                pct(a["missed_rate"]),
                str(sp["missed"]),
                pct(sp["missed_rate"]),
                str(sp["zero"]),
                str(sp["under_quarter"]),
                pct(sp["mean_coverage"]),
                ms(a["mean_ms"]),
                ms(a["median_ms"]),
                ms(a["p95_ms"]),
            ]
        )
    y = table(
        [
            "Код",
            "Детектор / чтение / px",
            "CER",
            "WER",
            "CER°",
            "WER°",
            "БТ",
            "ЛП",
            "ЛО",
            "Сбой",
            "Текст",
            "%",
            "Блок",
            "%",
            "Ноль",
            "<25%",
            "Покр.",
            "Ср., мс",
            "p50",
            "p95",
        ],
        [
            42,
            174,
            50,
            53,
            50,
            51,
            36,
            35,
            35,
            40,
            42,
            45,
            44,
            49,
            44,
            47,
            51,
            64,
            62,
            62,
        ],
        body,
        122,
        2,
        20.55,
        10.7,
        (17,),
        ["ocr"] * 26,
        best_cells(body, [2, 3, 13], [2, 3, 13]),
        header=9.9,
    )
    y = para(
        L,
        y + 22,
        "CER и WER измеряют расстояние редактирования по символам и словам. Знак ° означает приведение регистра и замену ё на е. БТ — изображения без текста по эталону. ЛП — на них найден текст. ЛО — пропущены все надписи. Зелёным отмечены минимумы CER, WER и доли пропущенных блоков.",
        size=11.5,
        leading=16,
    )
    y = para(
        L,
        y + 5,
        "«Текст» показывает число и долю невосстановленных фраз по сходству строк. «Блок» даёт число и долю областей с покрытием меньше 10%. «Ноль» и «<25%» считают блоки с нулевым покрытием и с покрытием меньше четверти. «Покр.» — средняя доля площади, найденной детектором.",
        size=11.5,
        leading=16,
    )
    assert y < 806


def vlm_page():
    start(
        "10 вариантов генерации описаний",
        "Компоненты     /     VLM",
        "vlm",
        "Время VLM относится к обработке картинок при подготовке индекса. Текст запроса модели описания не получают. Для всех вариантов использован один набор из 100 картинок.",
    )
    body = []
    timing = []
    for k in sorted(VLM):
        a = VLM[k]
        u = a["runtime"]
        body.append(
            [
                getid(k),
                a["name"],
                getid(a["ocr_variant"]),
                "Краткий" if a["prompt"] == "short" else "Полный",
                a["max_side"],
                a["max_visual_tokens"],
                a["parallel"],
                intnum(a["vram_sample_mib"]),
                u["ok"],
                u["retries"],
                num(u["tokens_input_mean"], 1),
                num(u["tokens_final_mean"], 1),
            ]
        )
        timing.append(
            [
                getid(k),
                num(u["vlm_total_s"], 2),
                num(u["first_20_s"], 2),
                ms(u["vlm_last_80_ms"]),
                ms(u["vlm_all_ms"]),
                ms(u["ocr_ms"]),
                ms(u["estimated_serial_ms"]),
                num(u["single_job_median_ms"] / 1000, 2),
                num(u["single_job_p95_ms"] / 1000, 2),
                num(u["projected_vlm_all_30000_h"], 2),
            ]
        )
    y = table(
        [
            "Код",
            "Модель и формат",
            "OCR",
            "Промпт",
            "px",
            "Виз. ток.",
            "Слоты",
            "MiB",
            "OK",
            "Повторы",
            "Вход",
            "Выход",
        ],
        [56, 295, 60, 78, 56, 83, 67, 67, 52, 80, 74, 75],
        body,
        rowh=21.5,
        size=11.4,
        left=4,
    )
    y = para(
        L,
        y + 19,
        "«Виз. ток.» — лимит визуальных токенов. MiB — наблюдаемое использование памяти по модели. Вход и выход — среднее число токенов в успешной попытке. Полный и краткий промпты сохранены вместе с настройками запусков. V05 не получает текст OCR.",
        size=11.5,
        leading=15,
    )
    y = heading(y + 19, "Пропускная способность и задержка одного задания")
    y = table(
        [
            "Код",
            "100 шт., с",
            "20 первых, с",
            "80 посл., мс",
            "VLM ср., мс",
            "OCR, мс",
            "Вместе, мс",
            "p50, с",
            "p95, с",
            "30 тыс., ч",
        ],
        [55, 98, 120, 128, 112, 100, 111, 102, 100, 105],
        timing,
        y,
        rowh=20.6,
        size=11.25,
        hi=(4,),
    )
    y = para(
        L,
        y + 19,
        "Среднее VLM делит суммарное время пакетов на число изображений. «Вместе» складывает средние затраты OCR и VLM при последовательном запуске. p50 и p95 отражают время выполнения отдельного задания в параллельной очереди. Последняя колонка — линейный прогноз только для VLM.",
        size=11.4,
        leading=15,
    )
    assert y < 806


def vlm_fields():
    start(
        "Заполненность полей и точность описаний",
        "Компоненты     /     Проверка VLM",
        "vlm2",
        "В верхней таблице указано число непустых полей на 100 картинках. Валидность структуры JSON проверена отдельно от правильности объяснений.",
    )
    fields = "caption meaning use_cases mood topics audience tags synthetic_queries safety_labels.flags".split()
    body = []
    review = []
    for k in sorted(VLM):
        a = VLM[k]
        body.append([getid(k), a["name"]] + [a["nonempty"][field] for field in fields])
        if a["review"]:
            row = [getid(k), a["model"]]
            for field in ("caption_grade", "meaning_grade"):
                s = a["review"][field]
                row.extend([s["n0"], s["n1"], s["n2"], num(s["mean"])])
            review.append(row)
    y = table(
        [
            "Код",
            "Модель",
            "Сцена",
            "Смысл",
            "Ситуации",
            "Эмоции",
            "Темы",
            "Аудитория",
            "Теги",
            "Запросы",
            "Флаги",
        ],
        [58, 289, 68, 72, 83, 83, 80, 101, 70, 94, 71],
        body,
        rowh=22.5,
        size=11.5,
        left=2,
    )
    y = para(
        L,
        y + 20,
        "Все 1 000 записей прошли проверку формата. Валидационные прогоны дали пустые списки флагов модерации во всех 1 000 случаях. Этот результат не подтверждает безопасность изображений. Синтетические запросы в поиск и в оценку качества не включались.",
        size=12.3,
        leading=17,
    )
    y = heading(y + 25, "Слепая оценка на 15 мемах dev")
    y = table(
        [
            "Код",
            "Модель",
            "Сцена 0",
            "1",
            "2",
            "Ср. сцена",
            "Смысл 0",
            "1",
            "2",
            "Ср. смысл",
        ],
        [55, 246, 97, 69, 69, 110, 105, 69, 69, 110],
        review,
        y,
        rowh=25,
        size=12,
        left=2,
        hi=(5, 9),
    )
    y = para(
        L,
        y + 23,
        "Один ИИ-рецензент смотрел на изображения и ответы без названий генераторов. Оценка 0 означает ошибку или пропуск, 1 — частичное соответствие, 2 — точный ответ. Для остальных семи профилей такой оценки нет. Каждая из трёх моделей полностью объяснила шутку в 3 из 15 случаев.",
        size=12.3,
        leading=17,
    )
    y = heading(y + 21, "Повторяемость первой партии")
    y = para(
        L,
        y + 8,
        "При повторе V01 на тех же 20 мемах LFM3 сформировала 20 допустимых ответов за 11,84 с. Первая серия заняла 22,09 с. Дословно совпали 12 описаний сцен, 5 объяснений и 3 набора запросов. Изменение формулировки само по себе не означает ошибку.",
        size=12.3,
        leading=17,
    )
    assert y < 806


def extra_page():
    start(
        "Дополнительные проверки компонентов",
        "Компоненты     /     Отдельные серии",
        "extra",
        "Эти серии показывают чувствительность к предобработке и точности весов. Они проводились отдельно от основного сравнения. Время дано в миллисекундах.",
    )
    body = []
    for group, label in [
        ("latency_dev", "INT8"),
        ("latency_medium_dev", "Размер модели"),
        ("timing_dev", "Предобработка"),
        ("pilot_dev", "Пилот INT8"),
    ]:
        for x in COMP["extra"][group]:
            v = x["variant"]
            body.append(
                [
                    label,
                    getid(v),
                    short_ocr(OCR[v]),
                    x.get("n_observations", x.get("images", 60)),
                    ms(x["mean_ms"]),
                    ms(x["median_ms"]),
                    ms(x["p95_ms"]),
                ]
            )
    y = table(
        ["Серия OCR", "Код", "Вариант", "Наблюдения", "Ср. на мем", "p50", "p95"],
        [170, 80, 309, 146, 128, 108, 108],
        body,
        rowh=21.3,
        size=11.8,
        left=3,
        hi=(4,),
        seps=(3, 5, 9),
    )
    y = para(
        L,
        y + 21,
        "Сравнивать длительность корректнее внутри одной серии. В парных запусках перевод Cyrillic Small в INT8 не дал устойчивого ускорения. В подготовке OCR настраивали предварительную обработку и пороги уверенности только на dev.",
        size=12.2,
        leading=17,
    )
    cp = data("results/cpu_pair.json")
    y = heading(y + 20, "BGE-M3 на CPU при четырёх потоках")
    rows = []
    for k in ("bgecpu", "bge8"):
        r = cp[k]
        rows.append(
            [
                MODEL[k],
                num(r["state_bytes"] / 2**20, 1),
                r["linear_int8"],
                ms(r["doc_ms"]),
                ms(r["p50_ms"]),
                ms(r["p95_ms"]),
            ]
        )
    y = table(
        [
            "Кодировщик",
            "Объём, MiB",
            "Слоёв INT8",
            "Документ",
            "Запрос p50",
            "Запрос p95",
        ],
        [240, 174, 177, 177, 174, 170],
        rows,
        y,
        rowh=25,
        size=12,
    )
    y = para(
        L,
        y + 22,
        f"В этой парной проверке средний косинус векторов двух версий равен {num(cp['mean_cosine'])}. Значения относятся к самому кодировщику. Полный ответ каждой поисковой конфигурации с BGE-M3 приведён на страницах 30–47.",
        size=12.2,
        leading=17,
    )
    y = heading(y + 22, "Что доступно в приложенных файлах")
    y = para(
        L,
        y + 7,
        "В components.json находятся конфигурации OCR и VLM, срезы по языкам, порогам уверенности, парные разницы и сведения о конвертации. В файле search.csv есть полные имена вариантов и все значения с исходной точностью. Запросы к рабочему каталогу для замера задержки не выполнялись.",
        size=12.2,
        leading=17,
    )
    assert y < 808


def catalog_page(m, title, part, keys):
    if m == "direct":
        title = "Mistral и Qwen3-VL-Embedding-2B"
        sub = "Режим «Вместе» подаёт картинку и OCR в один проход Qwen. В смесях векторы картинки и надписи O08 объединены по весу. Через дробь указаны предел стороны и размерность."
    elif m == "bm25s":
        label = [
            "Исходные токены OCR",
            "Нормализация OCR",
            "Лемматизация OCR",
            "Лемматизация описаний",
        ][part]
        title = "BM25s   /   " + label
        sub = "Поиск на CPU по непустому тексту. k1 = 1,5 и b = 0,75. Документом служит надпись или автоматически созданное описание. Эмбеддинг запроса для этих строк не вычисляется."
    else:
        title = (
            title
            + "   /   "
            + [
                "Векторы OCR",
                "RRF надписей",
                "Описания",
                "Гибрид и четыре канала",
                "Смеси V01–V05",
                "Смеси V06–V10",
            ][part]
        )
        mode = [
            "Только векторы распознанных надписей. Пустые надписи исключены из индекса.",
            "Объединены BM25 с лемматизацией и векторный поиск по одной надписи.",
            "Векторный поиск по описанию и его сочетание с BM25 того же описания через RRF.",
            "Гибрид объединяет BM25 надписи и вектор описания. RRF × 4 объединяет слова и векторы надписи и описания.",
            "Взвешенная сумма сходств с надписью и описанием. V05 не видит OCR при генерации. Для смеси используется O11.",
            "Взвешенная сумма сходств с надписью и описанием. В строке указан вес надписи.",
        ][part]
        sub = f"{device(m)}   /   {ENC[m]['dimension']}D      " + mode
    a, b = CHAPTER[m]
    start(
        title,
        "Результаты     /     "
        + str(len(keys))
        + " вариантов     /     "
        + str(part + 1)
        + " из "
        + str(b - a + 1),
        f"{m}{part + 1}",
        sub,
        (
            title
            if m == "direct"
            else title.split("   /   ")[0] + " · " + title.split("   /   ")[-1]
            if part == 0
            else title.split("   /   ")[-1]
        ),
        parent=part > 0,
    )
    assert page == a + part
    fields = [
        "№ dev",
        "Конфигурация",
        "Часть",
        "Q",
        "H1",
        "H5",
        "MRR",
        "NDCG",
        "R10",
        "MAP",
        "T5",
        "T10",
        "T-MRR",
        "Ср.",
        "p50",
        "p95",
        "Ср.",
        "p50",
        "p95",
        "мс/мем",
    ]
    widths = [43, 163, 40] + [52] * 10 + [50] * 3 + [53, 53, 53, 56]
    xs, y = hcols(fields, widths, 138, left=3, size=9.95, hi=(16,), height=23)
    for x, end, t in [
        (0, 3, "Профиль"),
        (3, 10, "Качество поиска"),
        (10, 13, "Исходный мем"),
        (13, 16, "Ядро · мс"),
        (16, 19, "HTTP · мс"),
        (19, 20, "Индекс"),
    ]:
        text(
            xs[x] + 5,
            130,
            t,
            10.15,
            "Strong",
            BLUE if x == 16 else DIM,
            maxw=xs[end] - xs[x] - 9,
        )
    height = min(37.5, 617 / len(keys))
    for j, k in enumerate(keys):
        d, t = D["dev"][k], D["test"][k]
        mid = y + height / 2
        if j % 2:
            rect(L, y, WIDTH, height, LIGHT)
        rect(xs[16], y, xs[17] - xs[16], height, SOFT)
        text(xs[0] + 5, mid + 3.4, str(int(d["position"])), 10.4, "Strong", MID)
        link = "vlm" if k[1].split(":")[0] in VLM else ("guide" if direct(k) else "ocr")
        text(
            xs[1] + 5,
            mid - 2.0,
            code(k),
            10.45,
            "Strong",
            BLUE,
            maxw=xs[2] - xs[1] - 9,
            link=link,
        )
        text(
            xs[1] + 5,
            mid + 8.45,
            short_variant(k),
            9.35,
            "Body",
            DIM,
            maxw=xs[2] - xs[1] - 9,
        )
        for ii, r in enumerate((d, t)):
            yrow = mid + (ii - 0.5) * min(15, height / 2) + 3.6
            text(
                xs[2] + 5,
                yrow,
                r["split"],
                9.6,
                "Strong" if ii else "Body",
                INK if ii else DIM,
            )
            values = [num(r[col]) for col in ["quality"] + METRICS] + [
                ms(r[z]) for z in ("query_mean_ms", "p50_ms", "p95_ms")
            ]
            for i, v in enumerate(values, 3):
                text(
                    xs[i + 1] - 5,
                    yrow,
                    v,
                    10.35,
                    "Strong" if i == 3 else "Body",
                    INK if ii else MID,
                    "right",
                    xs[i + 1] - xs[i] - 9,
                )
        for i, v in enumerate(
            [ms(actual(k, z)) for z in ("http_mean", "http_p50", "http_p95")]
            + [ms(d["index_ms"])],
            16,
        ):
            text(
                xs[i + 1] - 5,
                mid + 3.5,
                v,
                10.75,
                "Bold" if i == 16 else "Body",
                BLUE if i == 16 else INK,
                "right",
                xs[i + 1] - xs[i] - 10,
            )
        y += height
        line(y)
    if y < 730:
        y = para(
            L,
            y + 26,
            "Первая строка относится к dev, вторая — к test. Q объединяет H5, MRR, NDCG и R10 с равным весом. MRR, NDCG, MAP и T-MRR вычислены по первой десятке.",
            size=11.6,
        )
        para(
            L,
            y + 5,
            "Нажмите на синий код, чтобы перейти к настройкам. В синем столбце указано среднее время полного ответа. Этот замер сделан после выбора рабочего режима.",
            size=11.6,
        )
    text(
        L,
        798,
        "Время HTTP общее для пары строк, 16 запросов dev. Ядро измерено отдельно на 240 и 160 запросах. Индекс указан по замеру dev на 100 мемах.",
        10.6,
        "Body",
        DIM,
    )
    text(R, 798, "Коды OCR", 10.6, "Strong", BLUE, "right", link="ocr")
    text(R - 89, 798, "Коды VLM", 10.6, "Strong", BLUE, "right", link="vlm")


def pack():
    output = []
    for k in Q:
        pg = REG[k][1]
        for split in ("dev", "test"):
            r = D[split][k]
            output.append(
                dict(
                    pdf_page=pg,
                    model_name=label_model(k),
                    variant=code(k),
                    source_label=short_variant(k),
                    http_split="dev",
                    **r,
                    **{
                        a: b for a, b in HTTP[k].items() if a not in ["model", "method"]
                    },
                )
            )
    write(OUT / "search.csv", output)
    write(
        OUT / "edge.csv",
        [
            dict(
                pdf_page=3,
                model_name=MODEL[r["model"]],
                http_split="dev",
                **r,
                **{
                    a: b
                    for a, b in HTTP[key(r)].items()
                    if a not in ["model", "method"]
                },
            )
            for r in RR
        ],
    )
    intervals = read("results/test/intervals.csv")
    converted = []
    for x in intervals:
        if x["method"].split(":")[-1] in ("raw", "norm", "lemma"):
            if x["model"] != "arctic":
                continue
            x["model"] = "bm25s"
        if x["method"].endswith(":edge"):
            x["method"] += ":20:0.25"
        assert key(x) in HTTP
        converted.append(x)
    assert len(converted) == 1458 * 9
    write(OUT / "intervals.csv", converted)
    from src.mistral_mm import REVISION, WEIGHT_SHA

    info = data("experiments/encoders.json")
    info["models"]["mistral"] = dict(
        repo="mistralai/Mistral-Multimodal-Embed-1B",
        revision=REVISION,
        weight_sha256=WEIGHT_SHA,
        dimension=1024,
        precision="BF16",
    )
    info["reranker"] = data("results/rerank/winner/dev.json")
    info["production"] = data("experiments/frozen.json")["production"]
    info["rerank_selected"] = data("experiments/rerank_frozen.json")
    info["switch_latency"] = data("results/validation/api_switch.json")
    info["cpu_during_index"] = data("results/validation/api_cpu_auto_during_index.json")
    info["cpu_comparison"] = data("results/cpu_pair.json")
    (OUT / "encoders.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    old = read("results/validation/api_latency.csv")
    samples = data("results/validation/api_samples.json")
    for s in old:
        for name in ("http_ms", "engine_ms"):
            s[name + "_mean"] = np.mean(
                [r[name] for r in samples if r["mode"] == s["mode"]]
            )
    write(OUT / "api_latency.csv", old)
    import pymupdf as pdf

    with pdf.open(OUT / "pages.pdf") as doc:
        for path in [
            OUT / "search.csv",
            OUT / "edge.csv",
            OUT / "http-samples.csv",
            OUT / "components.json",
            OUT / "intervals.csv",
            OUT / "encoders.json",
            OUT / "api_latency.csv",
            Path("results/validation/api_samples.json"),
        ]:
            doc.embfile_add(path.name, path.read_bytes(), filename=path.name)
        assert len(doc) == page == 83
        doc.save(OUT / "assembled.pdf", garbage=4, deflate=True)
    (OUT / "assembled.pdf").replace("results/Memdex-models.pdf")
    (OUT / "pages.pdf").unlink()


def render():
    global c
    init()
    c = Canvas(str(OUT / "pages.pdf"), pagesize=(W, H), pageCompression=1)
    c.setTitle("Memdex · Все модели, качество и время ответа")
    c.setAuthor("Memdex")
    c.setCreator("Memdex")
    c.setSubject(
        "Качество на dev и test, OCR, VLM, векторный и лексический поиск, реранкер и время ответа HTTP"
    )
    front()
    top_page()
    edge_page()
    live_page()
    contents()
    guide()
    ocr_page()
    ocr_split("dev")
    ocr_split("test")
    vlm_page()
    vlm_fields()
    extra_page()
    for model, label, _, chunks in GROUPS:
        for i, chunk in enumerate(chunks):
            catalog_page(model, label, i, chunk)
    c.save()
    print(page, "pages")
    if not DRAFT:
        pack()


if __name__ == "__main__":
    sys.path.append(".venv/atlas-tools")
    render()
