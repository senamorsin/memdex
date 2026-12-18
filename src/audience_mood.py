"""Conservative evidence-based screening of existing model labels.

Output labels are normalized forms of labels present in VLM output. Evidence
is an automatic text or OCR fragment, not a human verification.
"""

import json
import re
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.normalize import lemma

INPUT = Path("data/full/indexed.parquet")
OUTPUT = Path("data/full/audience_mood.parquet")
FIELDS = ("ocr_raw", "caption", "meaning", "topics", "tags")
WORD = re.compile(r"[а-яa-z0-9]+")

# One-word groups only. A reference to a group provides evidence of the topic,
# but does not independently establish who the intended audience really is.
AUDIENCE = {
    "студент",
    "школьник",
    "ученик",
    "учитель",
    "преподаватель",
    "родитель",
    "программист",
    "разработчик",
    "дизайнер",
    "педагог",
    "врач",
    "медик",
    "пациент",
    "спортсмен",
    "футболист",
    "хоккеист",
    "музыкант",
    "путешественник",
    "сотрудник",
    "начальник",
    "водитель",
    "повар",
    "инженер",
    "бухгалтер",
    "ученый",
    "покупатель",
    "продавец",
    "коллега",
    "учительница",
    "пользователь",
    "геймер",
    "ребенок",
    "подросток",
}
# Generic humour, irony and neutral affect are excluded. The word itself must
# occur in another field, so this intentionally has a low coverage.
MOOD = {
    "радость",
    "радостный",
    "счастливый",
    "печаль",
    "грустный",
    "грусть",
    "усталость",
    "усталый",
    "злость",
    "злой",
    "раздражение",
    "раздраженный",
    "разочарование",
    "разочарованный",
    "тревога",
    "тревожный",
    "страх",
    "испуг",
    "испуганный",
    "удивление",
    "удивленный",
    "надежда",
    "надежный",
    "спокойный",
    "спокойствие",
    "паника",
    "паникующий",
    "смущение",
    "смущенный",
    "неловкость",
    "неловкий",
    "одиночество",
    "одинокий",
    "зависть",
    "завистливый",
    "гордость",
    "гордый",
    "обида",
    "обиженный",
    "недовольство",
    "недовольный",
    "непонимание",
    "напряжение",
    "напряженный",
}
# These broad single-word labels do not identify a well-defined audience.
AUDIENCE -= {"пользователь", "ребенок", "подросток", "начальник", "коллега"}
MOOD -= {"надежный"}
AUDIENCE_NAMES = dict(
    zip(
        (
            "студент школьник ученик учитель преподаватель родитель программист разработчик дизайнер педагог "
            "врач медик пациент спортсмен футболист хоккеист музыкант путешественник сотрудник водитель "
            "повар инженер бухгалтер ученый покупатель продавец учительница геймер"
        ).split(),
        (
            "Студенты Школьники Ученики Учителя Преподаватели Родители Программисты Разработчики Дизайнеры Педагоги "
            "Врачи Медики Пациенты Спортсмены Футболисты Хоккеисты Музыканты Путешественники Сотрудники Водители "
            "Повара Инженеры Бухгалтеры Учёные Покупатели Продавцы Учителя Геймеры"
        ).split(),
    )
)
MOOD_GROUPS = {
    "Радость": (
        "радость радостный счастливый",
        "радость радостный счастливый улыбка улыбаться улыбнуться",
    ),
    "Грусть": ("грусть грустный печаль", "грусть грустный печаль печальный"),
    "Усталость": ("усталость усталый", "усталость усталый уставший"),
    "Злость": ("злость злой", "злость злой"),
    "Раздражение": ("раздражение раздраженный", "раздражение раздраженный"),
    "Разочарование": ("разочарование разочарованный", "разочарование разочарованный"),
    "Тревога": ("тревога тревожный", "тревога тревожный"),
    "Страх": ("страх испуг испуганный", "страх испуг испуганный"),
    "Удивление": ("удивление удивленный", "удивление удивленный удивляться"),
    "Надежда": ("надежда", "надежда"),
    "Спокойствие": ("спокойствие спокойный", "спокойствие спокойный"),
    "Паника": ("паника паникующий", "паника паникующий"),
    "Смущение": ("смущение смущенный", "смущение смущенный"),
    "Неловкость": ("неловкость неловкий", "неловкость неловкий"),
    "Одиночество": ("одиночество одинокий", "одиночество одинокий"),
    "Зависть": ("зависть завистливый", "зависть завистливый"),
    "Гордость": ("гордость гордый", "гордость гордый"),
    "Обида": ("обида обиженный", "обида обиженный"),
    "Недовольство": ("недовольство недовольный", "недовольство недовольный"),
    "Непонимание": ("непонимание", "непонимание"),
    "Напряжение": ("напряжение напряженный", "напряжение напряженный"),
}
LABEL_MOODS = {
    lemma(w): name for name, (labels, _) in MOOD_GROUPS.items() for w in labels.split()
}
SIGNALS = {
    name: {lemma(w) for w in signals.split()}
    for name, (_, signals) in MOOD_GROUPS.items()
}
NEGATIVE = {"не", "нет", "без", "ни", "никогда", "никакой", "отсутствие"}


def norm(text):
    return unicodedata.normalize("NFKC", text or "").lower().replace("ё", "е")


def tokens(text):
    return {lemma(x) for x in WORD.findall(norm(text)) if len(x) >= 3}


def source_fragments(row):
    output = []
    for field in FIELDS:
        value = row.get(field)
        values = value if isinstance(value, list) else [value]
        for value in values:
            if not isinstance(value, str) or not value.strip():
                continue
            for fragment in re.split(r"[\n.!?]+", value):
                fragment = " ".join(fragment.split())
                if fragment:
                    words = tokens(fragment)
                    if "python" in words and words & {
                        "код",
                        "code",
                        "программа",
                        "скрипт",
                    }:
                        words.add("python_code")
                    if "visual studio code" in norm(fragment) or "vs code" in norm(
                        fragment
                    ):
                        words.add("vscode")
                    output.append((field, fragment, words))
    return output


def select(values, kind, sources):
    selected, evidence, used = [], {}, set()
    for label in values or []:
        if not isinstance(label, str):
            continue
        words = WORD.findall(norm(label))
        if len(words) != 1:
            continue
        value = lemma(words[0])
        canonical = (
            AUDIENCE_NAMES.get(value) if kind == "audience" else LABEL_MOODS.get(value)
        )
        if not canonical or canonical in used:
            continue
        signals = {value} if kind == "audience" else SIGNALS[canonical]
        if kind == "audience" and value in {"программист", "разработчик"}:
            signals |= {"программирование", "pycharm", "vscode", "python_code"}
        # Refuse the label if any relevant fragment explicitly negates it.
        if any(
            signals & source_words and NEGATIVE & set(WORD.findall(norm(fragment)))
            for _, fragment, source_words in sources
        ):
            continue
        for field, fragment, source_words in sources:
            if signals & source_words:
                used.add(canonical)
                selected.append(canonical)
                evidence[canonical] = {
                    "field": field,
                    "text": fragment[:300],
                    "source_label": label,
                    "matched_terms": sorted(signals & source_words),
                }
                break
    return selected or None, json.dumps(
        evidence, ensure_ascii=False
    ) if evidence else None


def main():
    fields = ["id", "audience", "mood", *FIELDS]
    rows = pq.read_table(INPUT, columns=fields).to_pylist()
    result = []
    for row in rows:
        fragments = source_fragments(row)
        audience, audience_evidence = select(row["audience"], "audience", fragments)
        mood, mood_evidence = select(row["mood"], "mood", fragments)
        result.append(
            dict(
                id=row["id"],
                audience=audience,
                mood=mood,
                audience_evidence=audience_evidence,
                mood_evidence=mood_evidence,
            )
        )
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("audience", pa.list_(pa.string())),
            ("mood", pa.list_(pa.string())),
            ("audience_evidence", pa.string()),
            ("mood_evidence", pa.string()),
        ]
    )
    temp = OUTPUT.with_suffix(".tmp.parquet")
    pq.write_table(
        pa.Table.from_pylist(result, schema=schema), temp, compression="zstd"
    )
    temp.replace(OUTPUT)
    print(
        json.dumps(
            {
                "rows": len(result),
                "audience": sum(bool(r["audience"]) for r in result),
                "mood": sum(bool(r["mood"]) for r in result),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
