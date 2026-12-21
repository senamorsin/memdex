"""A compact, aggregate-only PDF for the first local quality study."""

import argparse
import sqlite3
from contextlib import closing
from datetime import datetime
from zoneinfo import ZoneInfo

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from experiments.quality.context import (
    AXES,
    CONTROL,
    DATABASE,
    OUT,
    ROOT,
    digest,
    put,
    read,
)
from experiments.quality.evaluate import EVALUATION, TEST
from experiments.quality.train import DEVELOPMENT, TRAIN, verify_freeze

W, H = A4
L = 40
D = W - 2 * L
INK = "#1A1B17"
MUTED = "#535651"
EDGE = "#D6DAD3"
GRAY = "#F2F4F0"
LIME = "#D2FA48"
VIOLET = "#CAC6FF"
ACCENT = "#5346BE"
LABEL = ("Смешно", "Актуально", "Оба ответа «да»")
URL = "http://127.0.0.1:8735/results"
PAPER = OUT / "Memdex-quality.pdf"


def num(value, decimals=0):
    if value is None:
        return "—"
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def pct(value):
    return num(value * 100, 1) + " %" if value is not None else "—"


def interval(bounds):
    return "–".join(num(a, 3) for a in bounds)


class Page:
    def __init__(self, c, number, topic, title, stamp):
        self.c = c
        c.bookmarkPage(str(number))
        c.addOutlineEntry(title, str(number))
        self.box(L, 34, 13, 13, LIME, 6.5)
        self.text(L + 19, 46, "memdex", 16, True)
        self.text(L + 111, 44, topic.upper(), 8.3, True, MUTED)
        self.text(W - L, 44, stamp, 9.2, False, MUTED, right=True)
        self.line(61)
        self.text(L, 109, title, 26, True)
        self.line(783)
        self.link(805, "Открыть интерактивный отчёт", URL)
        self.text(
            W - L,
            805,
            f"Персональная модель   /   0{number}",
            9,
            True,
            MUTED,
            right=True,
        )

    def text(self, x, y, s, size=10, bold=False, ink=INK, right=False, limit=None):
        font = "Quality-Bold" if bold else "Quality"
        width = pdfmetrics.stringWidth(s, font, size)
        if width > (limit or (x - L if right else W - L - x)) + 0.2:
            raise ValueError(f"Too long {width:.1f} at {x},{y}: {s}")
        self.c.setFillColor(HexColor(ink))
        self.c.setFont(font, size)
        (self.c.drawRightString if right else self.c.drawString)(x, H - y, s)

    def box(self, x, y, w, h, color, radius=8):
        self.c.setFillColor(HexColor(color))
        self.c.roundRect(x, H - y - h, w, h, radius, stroke=0, fill=1)

    def line(self, y):
        self.c.setStrokeColor(HexColor(EDGE))
        self.c.setLineWidth(0.65)
        self.c.line(L, H - y, W - L, H - y)

    def link(self, y, s, url):
        self.text(L, y, s, 9.5, True, ACCENT)
        self.c.linkURL(
            url,
            (
                L,
                H - y - 3,
                L + pdfmetrics.stringWidth(s, "Quality-Bold", 9.5),
                H - y + 12,
            ),
            relative=0,
            thickness=0,
        )

    def section(self, y, title):
        self.text(L, y, title, 15, True)

    def prose(self, y, s, *, size=10.4, lines=4, x=L, w=D, ink=MUTED):
        text = simpleSplit(s, "Quality", size, w)
        if len(text) > lines:
            raise ValueError(f"Paragraph at {y} needs {len(text)} lines")
        for i, row in enumerate(text):
            self.text(x, y + i * size * 1.48, row, size, ink=ink, limit=w)

    def stats(self, y, triples):
        unit = (D - 16) / 3
        for i, (val, label) in enumerate(triples):
            x = L + (unit + 8) * i
            self.box(x, y, unit, 77, [LIME, GRAY, VIOLET][i], 12)
            self.text(x + 13, y + 37, val, 22, True, limit=unit - 24)
            self.text(x + 13, y + 59, label, 9.3, limit=unit - 24)

    def table(self, y, rows, widths, height=28, size=9.4):
        if abs(sum(widths) - D) > 1:
            raise ValueError("table width")
        for i, row in enumerate(rows):
            top = y + i * height
            x = L
            if not i:
                self.box(x, top, D, height, GRAY, 5)
            else:
                self.line(top + height)
            for j, (s, w) in enumerate(zip(row, widths, strict=True)):
                self.text(
                    x + w - 9 if j else x + 9,
                    top + height / 2 + 3.1,
                    s,
                    size,
                    bold=not i,
                    ink=INK if i else MUTED,
                    right=bool(j),
                    limit=w - 17,
                )
                x += w

    def close(self):
        self.c.showPage()


def test_page(p, study, test):
    data = test["labels"]
    r = data["both"]
    p.prose(
        136,
        f"На {study['n_train']} мемах выбрали модель. До открытия оставшихся {r['n']} ответов зафиксировали веса, порог и порядок всех тестовых карточек.",
        lines=2,
    )
    p.stats(
        177,
        [
            (f"{r['top_hits']} из {r['top_k']}", "в первой десятке"),
            (f"{r['positive']} из {r['n']}", "во всём тесте"),
            (num(r["auc"], 3), "ROC AUC двух «да»"),
        ],
    )
    p.section(293, "Где оказались удачные мемы")
    ordered = [v["both"] for v in sorted(read(TEST), key=lambda v: -v["scores"][2])]
    for i, vote in enumerate(ordered):
        x = L + i * (D - 10) / len(ordered) + 5 * (i // 10)
        p.box(x, 310, 14.4, 26, LIME if vote else GRAY, 4)
        p.text(x + 2, 326, str(i + 1).zfill(2), 7.4, bool(vote))
    p.prose(
        358,
        f"Каждая ячейка — одно место в рейтинге. Зелёным отмечены смешные и актуальные мемы. При случайном порядке вероятность получить столько же или больше попаданий в первой десятке составляет {pct(r['top_random_tail'])}. Такой результат вполне мог получиться случайно.",
        lines=3,
    )
    p.section(439, "Что получилось на закрытом тесте")
    rows = [("Критерий", "ROC AUC", "Интервал 95 %", "AP", "Верно")]
    for label, key in zip(LABEL, AXES, strict=True):
        m = data[key]
        rows.append(
            (
                label,
                num(m["auc"], 3),
                interval(m["ci95"]["auc"]),
                num(m["ap"], 3),
                f"{m['correct']} из {m['n']}",
            )
        )
    p.table(455, rows, [135, 86, 125, 69, 100], height=29)
    p.prose(
        592,
        "ROC AUC оценивает порядок положительных и отрицательных примеров. У случайного ранжирования ожидается 0,5. AP усредняет точность по позициям с положительным ответом. Интервалы получены на 5 000 повторных выборках с сохранением долей классов.",
        size=9.7,
        lines=3,
    )
    p.box(L, 654, D, 107, GRAY, 14)
    p.text(L + 18, 682, "Основная выдача остаётся прежней", 13, True)
    p.prose(
        704,
        f"При выбранном пороге модель нашла {r['tp']} удачных мема, пропустила {r['fn']} и ошибочно выбрала ещё {r['fp']}. Постоянный ответ «нет» дал бы {r['train_majority_hits']} совпадения из {r['n']}. На действующей базе подготовлено слепое сравнение подборки со случайными мемами.",
        x=L + 18,
        w=D - 36,
        lines=3,
        size=9.7,
        ink=INK,
    )
    p.close()


def methods_page(p, dev):
    a = dev["metrics"]
    votes = read(TRAIN) + read(TEST)
    funny = [r for r in votes if r["funny"] == 1 and r["current"] is not None]
    stale = sum(1 for r in funny if r["current"] == 0)
    p.prose(
        136,
        "Сравнили 27 вариантов. Для юмора выбраны визуальные признаки Mistral. Для актуальности добавлен текст надписи в представлении BGE-M3. В итоговый рейтинг идёт меньшая из двух оценок. Даты публикации неизвестны.",
        lines=3,
    )
    p.section(213, "Сравнение на обучающей части")
    rows = [("Признаки и метод", "Смешно", "Актуально", "Два «да»")]
    variants = [
        ("mistral_image", "Mistral · изображение"),
        ("image_text", "Mistral и BGE-M3 · надпись"),
        ("qv_joint", "Qwen · изображение и текст"),
        ("svm_rbf", "SVM с ядром RBF"),
        ("qwen_judge", "Прямой ответ Qwen3-VL"),
        ("weak_nish", "Mistral и нишевые мемы"),
        ("weak_cat", "Mistral и «Мёртвый кот»"),
        ("weak_light", "Mistral и обе папки · вес 10 %"),
    ]
    for method, title in variants:
        rows.append(
            (title, *(num(a[axis].get(method, {}).get("auc"), 3) for axis in AXES))
        )
    p.table(230, rows, [226, 92, 101, 96], height=25)
    p.prose(
        478,
        f"В таблице показан ROC AUC отдельных вариантов. Метки из двух дополнительных папок применялись только для юмора. Из {len(funny)} смешных мемов первой сессии лишь {stale} показались устаревшими. Для обучения этому различию пока мало примеров.",
        lines=3,
        size=9.8,
    )
    p.section(546, "Зависимость от выборки")
    if (OUT / "nested.json").is_file():
        nested = read(OUT / "nested.json")
        a1 = nested["metrics"]["both"]
        p.prose(
            568,
            f"В {nested['repeats'] * nested['folds']} внешних разбиениях вся процедура выбора повторялась заново. По двум «да» результат составил {num(a1['selection']['auc'], 3)} против {num(a1['baseline']['auc'], 3)} у простого варианта Mistral. Это дополнительная проверка на тех же {nested['n']} примерах.",
            lines=3,
        )
    p.section(644, "Что меняют дополнительные источники")
    if (OUT / "expanded.json").is_file():
        res = read(OUT / "expanded.json")
        pop = res["origins"]
        metrics = res["metrics"]
        p.prose(
            667,
            f"Добавили {num(pop['dead_cat_part1'])} мемов из «Мёртвого кота» и {num(pop['nish_memes'])} из нишевой папки. С общим весом 10 % от положительных ответов ROC AUC юмора составил {num(metrics['weak_light']['auc'], 3)}, с весом 25 % — {num(metrics['weak_mix']['auc'], 3)}. Исходная модель получила {num(metrics['baseline']['auc'], 3)}. Эта проверка использует только обучающую часть и не меняет прогнозы теста.",
            lines=6,
        )
    p.close()


def confirmed_transfer():
    """Only publish aggregate statistics from the participant's locked snapshot."""
    if not (CONTROL.is_file() and DATABASE.is_file()):
        return None
    stamp = digest(CONTROL)
    with closing(
        sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        if not db.execute(
            "SELECT 1 FROM locked_studies WHERE manifest_hash=?", (stamp,)
        ).fetchone():
            return None

    from experiments.quality.results import progress, verify_release

    trial = verify_release()
    protocol = OUT / "transfer_protocol.json"
    plan = read(protocol)
    result = progress(DATABASE, stamp, trial["arms"])
    if (
        not result["locked"]
        or plan["model"] != trial["model"]
        or plan["n"] != result["total"]
    ):
        raise ValueError("Mismatched transfer protocol")
    stats = result["stats"]
    if any(stats["both"][key]["total"] != plan["arm"] for key in ("top", "random")):
        raise ValueError("Mismatched group sizes")
    put(
        OUT / "transfer_results.json",
        {
            "protocol_sha256": digest(protocol),
            "locked_at": result["locked_at"],
            "primary": "both",
            "intervals": {"rate": "Wilson", "difference": "Newcombe 10"},
            "test": "Fisher exact, two-sided",
            "stats": stats,
        },
        lock=True,
    )
    return stats


def transfer_table(p, stats):
    def count(group):
        return f"{group['yes']} из {group['valid']}" if group["valid"] else "—"

    def points(value):
        if value is None:
            return "—"
        return ("+" if value > 0 else "") + num(value * 100, 1)

    rows = [("Критерий", "Модель", "Случайные", "Разница, п. п.", "p")]
    for key, label in (
        ("both", "Оба ответа «да»"),
        ("funny", "Смешно"),
        ("current", "Актуально"),
    ):
        s = stats[key]
        prob = s.get("p_two_sided")
        rows.append(
            (
                label,
                count(s["top"]),
                count(s["random"]),
                points(s.get("difference")),
                "< 0,001" if prob is not None and prob < 0.001 else num(prob, 3),
            )
        )
    p.table(620, rows, [142, 85, 110, 106, 72], height=21, size=9.0)
    bounds = stats["both"].get("difference_ci95")
    note = (
        f"Для двух «да» 95%-й интервал разницы долей по Ньюкомбу — от {points(bounds[0])} до {points(bounds[1])} п. п."
        if bounds
        else "Для оценки разницы по двум «да» не хватило полных ответов."
    )
    p.prose(
        723,
        "Сравнили 20 одобренных мемов из первых 80 с 20 случайными за пределами первой восьмидесятки. "
        + note
        + " Значения p получены двусторонним точным тестом Фишера.",
        size=9.2,
        lines=3,
    )
    p.link(771, "Открыть сравнение на этом компьютере", URL + "#transfer")


def archive_page(p, comparison=None):
    data = read(OUT / "catalogue.json")
    s = read(OUT / "robustness.json")
    clearance = ""
    if (OUT / "screened.json").is_file():
        pool = read(OUT / "screened.json").get("comparison_pool")
        if pool:
            clearance = f" Полный фильтр прошли {num(pool['visible'])} из них."
    p.prose(
        136,
        "Баллы рассчитаны отдельно от поиска. Для сравнения отобраны русскоязычные мемы с читаемым текстом без близких копий."
        + clearance,
        lines=3,
    )
    p.stats(
        178,
        [
            (num(data["total"]), "карточек в базе"),
            (num(data["domains"]["ru_text"]), "с чётким русским текстом"),
            (num(data["comparison_pool"]), "кандидата для теста"),
        ],
    )
    p.section(297, "Как меняется первая двадцатка")
    p.prose(
        320,
        f"Модель обучили заново {s['repetitions']} раз. Для каждого повтора взяли {s['n_train']} примеров с возвращением. Полосы показывают, сколько мемов из исходных двадцати в среднем удержалось в верхней части списка.",
        lines=3,
    )
    for i, (key, title, color) in enumerate(
        [
            ("shared_top20", "Сохранили место среди первых 20", VIOLET),
            ("top20_still_top_decile", "Остались в верхних 10 %", LIME),
        ]
    ):
        y = 398 + 64 * i
        score = s[key]["mean"]
        p.text(L, y, title, 11, True)
        p.text(W - L, y, num(score, 1) + " из 20", 11, True, right=True)
        p.box(L, y + 10, D, 17, GRAY)
        p.box(L, y + 10, D * score / 20, 17, color)
    origin = s["origin"]["archive"]["mistral_image"]["source_auc"]
    p.prose(
        526,
        f"Базу и «Мемач» легко отличить по изображению. Отдельная модель распознаёт источник с ROC AUC {num(origin, 3)}. Поэтому качество на «Мемаче» нельзя автоматически переносить на базу.",
        lines=3,
    )
    p.section(608, "Слепое сравнение на 40 карточках")
    if comparison:
        transfer_table(p, comparison)
        p.close()
        return
    p.prose(
        633,
        "В первой группе 20 одобренных мемов с лучшими оценками из верхних 80. Во второй — 20 случайных вне этой восьмидесятки. Обе группы прошли одинаковую проверку. Порядок перемешан, примеры из открытой галереи исключены.",
        lines=3,
    )
    p.prose(
        702,
        "Главный показатель — доля двух «да» в каждой группе. После подтверждения всех ответов в отчёте появятся результаты, интервалы и точный критерий Фишера.",
        lines=3,
    )
    p.link(760, "Перейти к сравнению на этом компьютере", URL + "#transfer")
    p.close()


def filter_page(p):
    data = read(OUT / "screened.json")
    audit = read(OUT / "ocr_audit.json")
    impact = read(OUT / "search_impact.json")
    p.prose(
        136,
        "Надпись, изображение и описание проверяются отдельно от юмора. Решение принимает правило с учётом предыдущих ограничений, словаря, NSFWJS и локальной Qwen3-VL. Метка 18+ отражает внутренние правила проекта.",
        lines=3,
    )
    p.stats(
        193,
        [
            (num(data["visible"]), "допущены фильтром"),
            (num(data["review"]), "ожидают проверки"),
            (num(data["adult"]), "получили метку 18+"),
        ],
    )
    reasons = data["adult_reasons"]
    p.prose(
        295,
        f"Основания для метки могут совпадать. Мат отмечен в {num(reasons.get('profanity', 0))} случаях, сексуальный смысл — в {num(reasons.get('sexual', 0))}, наркотики — в {num(reasons.get('drugs', 0))}. После аудита добавлены проверки сложных слов и намёков. Очередь выросла ещё на {num(data['followup']['added'])} карточку.",
        lines=3,
    )
    p.section(370, "Аудит 500 надписей до исправлений")
    rows = [("Выборка", "Случаев", "Словарь", "Скрыто", "Пропуск")]
    for k, label in [("random_visible", "Случайная"), ("challenge", "Сложные случаи")]:
        r = audit[k]
        d = r["core"]["held"]
        rows.append(
            (
                label + " · " + str(r["n"]),
                str(d["tp"] + d["fn"]),
                str(r["core"]["ocr"]["tp"]),
                str(d["tp"]),
                str(d["fn"]),
            )
        )
    p.table(387, rows, [175, 85, 85, 85, 85])
    excluded = sum(r["excluded"] for r in audit.values())
    p.prose(
        498,
        f"Подписи оценил ИИ без просмотра решений фильтра. Из расчётов исключено {excluded} неясных ответов. «Случаев» — сколько подписей содержали хотя бы одну основную тему. «Скрыто» учитывает и автоматические метки, и отправку на проверку по любой причине.",
        lines=4,
        size=9.8,
    )
    p.prose(
        562,
        "В сложной выборке намеренно много редких тем. Аудит по OCR не учитывает ошибки распознавания и смысл самого кадра. Исправленную версию нужно проверять на новых примерах с независимыми метками модераторов.",
        lines=3,
        size=9.8,
    )
    p.section(636, "Что произойдёт с поиском")
    rows = [("Запросы", "Число", "Hit@4 до", "Hit@4 после", "Hit@12 после")]
    for name, suffix in [("Весь тест", ""), ("Доступная цель", "_on_common")]:
        before, after = [impact[k + suffix] for k in ("before", "after")]
        rows.append(
            (
                name,
                num(before["n"]),
                pct(before["hit@4"]),
                pct(after["hit@4"]),
                pct(after["hit@12"]),
            )
        )
    p.table(650, rows, [134, 71, 90, 109, 111], height=23)
    p.prose(
        741,
        f"Повторно проверен сохранённый порядок Edge. Фильтр дополнительно скрыл {num(impact['newly_held_targets'])} целей. Hit@4 показывает долю запросов с нужным мемом в первых четырёх результатах.",
        lines=3,
        size=9.4,
    )
    p.close()


def retraining_page(p, summary):
    mem = summary["n_mem"]
    archive = summary["n_archive"]
    total = mem + archive
    p.prose(
        136,
        f"К {mem} оценкам из «Мемача», включая 30 из прежнего теста, добавили {archive} ответов "
        "из слепого сравнения. Затем сравнили первые двадцатки двух версий на одних и тех же "
        "кандидатах без оценок.",
        lines=3,
    )
    p.stats(
        187,
        [
            (num(total), "примеров для обучения v2"),
            (num(summary["n_unseen"]), "кандидатов без оценок"),
            (f"{summary['shared_top20']} из 20", "общих в топ-20 v1 и v2"),
        ],
    )
    p.section(302, f"Парная проверка на {archive} мемах из базы")
    p.prose(
        325,
        "Для каждой пары с разными ответами заново обучали модели без обоих мемов. "
        "У v1 сохранили исходные веса. ROC AUC показывает, как часто модель ставит мем "
        "с ответом «да» выше мема с ответом «нет». При равных баллах засчитывали половину очка.",
        lines=3,
        size=9.8,
    )
    rows = [("Модель и обучающие данные", *LABEL)]
    for key, title in (
        ("v1", "v1 · 70 из «Мемача»"),
        ("mem", f"Только «Мемач» · {mem}"),
        ("archive", f"Только база · {archive}"),
        ("pooled", f"v2 · {mem} + {archive}"),
        ("image", "v2 · только изображение"),
        ("text", "v2 · только надпись"),
        ("multimodal", "v2 · изображение и надпись для обеих оценок"),
    ):
        scores = summary["auc"][key]["all"]
        rows.append((title, *(num(scores[axis], 3) for axis in AXES)))
    rows.append(("Число пар", *(num(summary["pairs"]["all"][axis]) for axis in AXES)))
    p.table(370, rows, [246, 76, 86, 107], height=22, size=9.0)
    p.section(599, "Какие признаки использует v2")
    p.prose(
        621,
        "Mistral кодирует весь кадр, BGE-M3 — распознанную надпись. В каждом векторе 1 024 числа. "
        "Как и v1, модель оценивает юмор по изображению, а актуальность — по обоим векторам. "
        "Место в рейтинге определяет меньший из двух нормированных баллов.",
        lines=3,
        size=9.8,
    )
    p.box(L, 679, D, 82, GRAY, 14)
    p.text(L + 18, 706, "Почему нужна новая проверка", 13, True)
    p.prose(
        728,
        f"На отбор {archive} мемов из базы повлиял рейтинг v1. Поэтому сравнение носит "
        f"исследовательский характер. Итоговую v2 на всех {total} оценках ещё не проверяли "
        "на независимой выборке.",
        x=L + 18,
        w=D - 36,
        lines=2,
        size=9.5,
        ink=INK,
    )
    p.close()


def build(draft=False):
    for suffix in ("", "-Bold"):
        pdfmetrics.registerFont(
            TTFont(
                "Quality" + suffix,
                "/usr/share/fonts/truetype/dejavu/DejaVuSans" + suffix + ".ttf",
            )
        )
    study = verify_freeze()
    evaluation = read(EVALUATION)
    if (
        study["selected"] != ["mistral_image", "image_text", "mistral_image"]
        or study["mode"] != "min_axes"
        or study["n_train"] != 70
        or study["n_test"] != 30
    ):
        raise ValueError("This report describes only the first locked cohort")
    if evaluation["test_hash"] != digest(TEST):
        raise ValueError("mismatched predictions")
    if not draft and not all(
        (OUT / (k + ".json")).is_file()
        for k in ["expanded", "nested", "screened", "search_impact", "ocr_audit"]
    ):
        raise ValueError("finish the audits before publication")
    stamp = (
        datetime.fromisoformat(study["created"])
        .astimezone(ZoneInfo("Europe/Moscow"))
        .strftime("%d.%m.%Y")
    )
    path = ROOT / "inspection/quality-draft.pdf" if draft else PAPER
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    c = Canvas(str(tmp), pagesize=A4, pageCompression=1)
    c.setTitle("Memdex · Персональная модель и фильтр контента")
    c.setAuthor("Memdex")
    test_page(
        Page(c, 1, "Закрытый тест", "Что попало в десятку?", stamp), study, evaluation
    )
    methods_page(
        Page(c, 2, "Выбор метода", "Изображение и надпись", stamp), read(DEVELOPMENT)
    )
    comparison = None if draft else confirmed_transfer()
    archive_page(
        Page(c, 3, "Проверка на базе", "Устойчивость подборки", stamp), comparison
    )
    if not draft:
        filter_page(Page(c, 4, "Содержание", "Что скрывает фильтр", stamp))
        summary_path = OUT.parent / "quality_v2" / "summary.json"
        if comparison and summary_path.is_file():
            summary = read(summary_path)
            if summary.get("transfer_sha256") != digest(OUT / "transfer_results.json"):
                raise ValueError("Mismatched transfer results for quality v2")
            retraining_page(
                Page(c, 5, "Вторая версия", "Как изменился рейтинг", stamp), summary
            )
    c.save()
    tmp.replace(path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true")
    build(parser.parse_args().draft)
