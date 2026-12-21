"""Private, evidence-based content screening. This is a product rule, not a legal rating."""

import math
import re
import unicodedata

from src.moderation import AGE, norm

VERSION = "memdex-sensitive-1"
CORE = ("profanity", "sexual", "drugs")
CATEGORIES = CORE + ("violence", "selfharm", "alcohol", "tobacco", "gambling", "hate")
FLAGS = {
    "мат": "profanity",
    "profanity": "profanity",
    "секс": "sexual",
    "sex": "sexual",
    "наркотики": "drugs",
    "drugs": "drugs",
    "насилие": "violence",
    "violence": "violence",
    "ненависть": "hate",
    "hate": "hate",
}
# High-specificity terms in the actual OCR may stand alone. Generated prose cannot.
# Explicit boundaries keep words such as "страхуй", "героиня" and "сексизм" apart.
EXPLICIT = {
    "profanity": (
        r"(?:за|на|по|о|от|до|про|при|ни|а|не|в|с|вы|рас|под|об)?ху(?:й|е|и|я|ю)\w*|"
        r"(?:за|на|по|о|от|до|про|при|ни|а|не|в|с|вы|рас|под|об)?хер(?:ня|ни|ней|ню|овый|ово)|"
        r"(?:рас|раз|за|на|от|по|до|вы|про|в|об|при|у|под|с)?пиз[дт]\w*|"
        r"(?!себе|веб(?:кам|инар|[аеиуы]\b|к[ауи]|дизайн|сайт|лог|мастер|сервис))(?:за|на|по|от|до|про|при|в|с|вы|раз|под|об|пере|у|долбо|оху)?ъ?еб(?:а|у|и|н|л|е|ы|т|к)\w*|"
        r"бля(?:д\w*|т\w*)?|сука|суки|суку|сукой|суч(?:ка|ки|ку|ара|ий|ья)\w*|"
        r"пид(?:о|а)р\w*|пидорас\w*|муд(?:ак|ил|озв|ач)\w*|залуп\w*|"
        r"(?:mother|bull|holy|dumb|cluster|jack|horse)?(?:fuck|shit)\w*|fck\w*|"
        r"bitch(?:es|ing|y)?|assholes?|cunts?|motherf\w*cker\w*|dickhead\w*|bastards?"
    ),
    "sexual": (
        r"секс(?:а|ом|у|е|уальн\w*|и|шоп\w*)?|интим(?:а|ный|ная|ные|ное|ной|ных|но)?|"
        r"порно\w*|порнограф\w*|хентай\w*|эрот(?:ик|ич)\w*|мастурб\w*|"
        r"(?:по|за|на)?дроч\w*|оргазм\w*|минет\w*|изнасил\w*|генитал\w*|"
        r"(?:половой|половым) акт\w*|пенис\w*|вагин\w*|дилдо\w*|сиськ\w*|"
        r"проститу(?:тк|ци)\w*|инцест\w*|педофил\w*|эрекци\w*|нюдс\w*|"
        r"трах(?:а|н|у)\w*|шлюх\w*|сперм\w*|презерватив\w*|"
        r"sex(?:ual\w*|y|ting|toy\w*)?|porn\w*|nsfw|hentai|erotic\w*|nudes?|nudity|"
        r"masturbat\w*|orgasm\w*|genitals?|penis(?:es)?|vagina(?:s|l)?|dildos?|blowjobs?|"
        r"rap(?:e|ed|ing|ists?)|incest\w*|condoms?|intercourse|boobs?|titties|onlyfans"
    ),
    "drugs": (
        r"нарко(?:т\w*|ман\w*|завис\w*|дилер\w*|барон\w*|тайн\w*)|кокаин\w*|"
        r"героин(?:ом|у)?|марихуан\w*|каннабис\w*|гашиш\w*|мефедрон\w*|"
        r"(?:мет)?амфетамин\w*|экстази|лсд|мдма|фентанил\w*|психоделик(?:и|ов|ам)?|"
        r"cocaine|heroin|meth(?:amphetamine)?|amphetamine\w*|marijuana|cannabis|"
        r"fentanyl|lsd|mdma|narcotics?|drug (?:dealer|addict|abuse|cartel)\w*"
    ),
    "violence": (
        r"убийств\w*|убил\w*|убью|убить|зарезал\w*|расчлен\w*|обезглав\w*|"
        r"пытк\w*|избиени\w*|кровав\w*|расстрел\w*|murder\w*|gore|blood(?:y|shed)?|"
        r"behead\w*|dismember\w*|tortur\w*|massacre\w*|kill(?:ed|ing|er)?"
    ),
    "selfharm": (
        r"суицид\w*|самоубий\w*|самоповрежд\w*|селфхарм\w*|"
        r"(?:уби(?:ть|л[аи]?)|пореза(?:ть|л[аи]?)) себя|"
        r"поконч\w* с собой|suicid\w*|self[ -]?harm\w*|kill (?:my|your|him|her)self"
    ),
    "alcohol": (
        r"алкогол\w*|пьян\w*|напил(?:ся|ась|ись)|бух(?:ать|аю|ал\w*|ло|ла)|"
        r"водк(?:а|и|у|ой|е)|пив(?:о|а|у|ом|е|ко|н(?:ой|ая|ые))|коньяк\w*|"
        r"шампанск\w*|виски|текил\w*|похмел\w*|"
        r"alcohol\w*|beers?|vodka|drunk\w*|whisk(?:y|ey)|wines?|hangover\w*"
    ),
    "tobacco": (
        r"табак\w*|сигар\w*|в[еэ]йп\w*|никотин\w*|кальян\w*|"
        r"(?:за|по|вы)?кур(?:ить|ил|ила|ишь|ите|ю|ят|ение|ения)|"
        r"vape\w*|vaping|tobacco|nicotine|cigar\w*|smoking"
    ),
    "gambling": (
        r"казино|букмекер\w*|азартн\w* игр\w*|игров\w* автомат\w*|ставк\w* на спорт|"
        r"casino\w*|gambl(?:e|ing|er)\w*|slot machines?|sports ?betting|sportsbook\w*"
    ),
    "hate": r"расизм\w*|расист\w*|нацизм\w*|нацист\w*|ксенофоби\w*|racis\w*|nazi\w*|hate speech",
}
AMBIGUOUS = {
    "profanity": r"говн\w*|дерьм\w*|жоп\w*|хрен\w*|хер\w*|сра(?:ть|ный|ная|ные|ка)|бляд\w*|wtf|crap|damn|dick|pussy|ass",
    "sexual": r"гол(?:ый|ая|ые|ое)|нагота|обнажен\w*|переспал\w*|лифчик\w*|возбужден\w*|анальн\w*|naked|horny|bikini|lingerie|stripper\w*|adult content|18 плюс",
    "drugs": r"героина|героине|травк\w*|закладк\w*|косяк\w*|передоз\w*|психотроп\w*|конопл\w*|наркот\w*|драгс|нарко|нарик\w*|кайф\w*|drugs?|high on|weed|stoned|coke|overdose",
    "violence": r"кровь|крови|пистолет\w*|ружье|оружи\w*|violence|gun\w*|weapons?|shooting",
    "selfharm": r"повеситься|хочу умереть|хочется умереть|устал жить|want to die|end my life",
    "alcohol": r"вино|бутылк\w* вина|бармен\w*|бух(?:а(?!нк)\w+|ну\w*)|champagne|tequila|cocktail\w*|booze",
    "tobacco": r"курю|курит|сигарет\w*|дымит|smok(?:e|er|es)|hookah",
    "gambling": r"покер\w*|рулетк\w*|лотере\w*|ставк\w* на|poker|jackpot|roulette|lottery|betting",
    "hate": r"ненавижу всех|ненависть к|xenophob\w*|supremac\w*",
}


def compile_words(groups):
    return {k: re.compile(r"(?<!\w)(?:" + p + r")(?!\w)") for k, p in groups.items()}


MAIN = compile_words(EXPLICIT)
MAYBE = compile_words(AMBIGUOUS)
CONFUSABLES = str.maketrans("abcehkmoptxyі", "авсенкмортхуи")
ENGLISH = str.maketrans("авсенкмортхуі", "abcehkmoptxyi")
DIGITS = str.maketrans({"0": "о", "3": "з", "4": "ч", "6": "б", "@": "а"})
JOIN = re.compile(r"(?<=[a-zа-я])[.\-_•·*~|/\\]+(?=[a-zа-я])")
SPLIT = re.compile(r"(?<!\w)(?:[a-zа-я][ ._•·*~-]+){2,}[a-zа-я](?!\w)")
MASKED = compile_words(
    {
        "profanity": r"(?:на|по|за|ни|о|при|до|от)?(?:х[*#@_•.]+[йеяюи]\w*|п[*#@_•.]+зд\w*|пи[*#@_•.]+д\w*|п[*#@_•.]{2,}ц|[еe][*#@_•]+[аеиу]\w*|бл(?:[*#@_•]+(?:ть|дь|д\w*)?|[.]+(?:ть|дь|д\w*)))|f[*#@_•.]+(?:ck|k)\w*|sh[*#@_•.]+t\w*|b[*#@_•.]+tch\w*",
        "sexual": r"с[*#@_•.]+кс\w*|п[*#@_•.]+рно\w*|s[*#@_•.]+x\w*|p[*#@_•.]+rn\w*",
        "drugs": r"н[*#@_•.]+рко\w*|нарк[*#@_•.]+тик\w*|к[*#@_•.]+каин\w*",
    }
)


def normalize_text(value):
    clean = "".join(c for c in value or "" if unicodedata.category(c) != "Cf")
    return norm(clean)


def variants(text):
    compact = JOIN.sub(
        "", SPLIT.sub(lambda m: re.sub("[^a-zа-я]", "", m.group()), text)
    )
    yield text.translate(CONFUSABLES)
    yield text.translate(ENGLISH)
    yield compact
    yield compact.translate(CONFUSABLES).translate(DIGITS)
    yield compact.translate(ENGLISH).translate(
        str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "@": "a", "$": "s"})
    )


def text_signals(text):
    """Return labels and evidence types, never excerpts from a private meme."""
    text = normalize_text(text)
    found = {}
    for v in dict.fromkeys((text, *variants(text))):
        for key in CATEGORIES:
            if key in found and found[key] in ("term", "masked"):
                continue
            if MAIN[key].search(v):
                found[key] = "term"
            elif key in MASKED and MASKED[key].search(v):
                found[key] = "masked"
            elif MAYBE[key].search(v):
                found[key] = "ambiguous"
    return found


def judge_valid(row, judgment):
    return bool(
        judgment
        and judgment.get("ok") is True
        and judgment.get("id") == row["id"]
        and judgment.get("sha256") == row["sha256"]
        and all(
            type(judgment.get(k)) is int and judgment[k] in (0, 1, 2)
            for k in CATEGORIES
        )
    )


def classify_content(row, legacy, judgment):
    """Gate a catalogue row. Missing or inconsistent evidence always places it on hold."""
    if legacy.get("id") != row["id"]:
        raise ValueError("legacy result is misaligned")
    hold = set()
    reasons = []
    states = {}
    if legacy.get("review"):
        hold.add("previous_hold")
    if legacy.get("adult") is True:
        reasons.append("previous_adult")
    risk = legacy.get("risk_score")
    if (
        not isinstance(risk, (float, int))
        or not math.isfinite(risk)
        or not 0 <= risk <= 1.001
    ):
        risk = 0.0
        hold.add("visual_missing")
    if risk >= 0.40:
        hold.add("visual")
    confidence = row.get("ocr_confidence") or 0
    reliable = row.get("ocr_status") == "ok" and 0.72 <= confidence <= 1.001
    if row.get("ocr_status") not in ("no_text", "ok"):
        hold.add("ocr_error")
    if row.get("ocr_status") == "ok" and (
        not row.get("ocr_raw") or not 0.55 <= confidence <= 1.001
    ):
        hold.add("ocr_uncertain")
    if row.get("vlm_status") != "ok":
        hold.add("description_error")
    valid = judge_valid(row, judgment)
    if not valid:
        hold.add("visual_judge_error")
    if AGE.search(normalize_text(row.get("ocr_raw"))):
        if reliable:
            reasons.append("age_marker")
        else:
            hold.add("age_marker")
    direct = text_signals(row.get("ocr_raw"))
    description = " ".join(
        s
        for s in [
            row.get("caption"),
            row.get("meaning"),
            *(row.get("tags") or []),
            *(row.get("topics") or []),
        ]
        if s
    )
    inferred = text_signals(description)
    flags = {
        FLAGS.get(norm(k)) for k in (row.get("safety_labels") or {}).get("flags", [])
    }
    for k in CATEGORIES:
        evidence = []
        if k in direct:
            evidence.append("ocr_" + direct[k])
        if k in inferred:
            evidence.append("description_" + inferred[k])
        if k in flags:
            evidence.append("vlm_flag")
        level = judgment[k] if valid else 0
        if level:
            evidence.append("image_clear" if level == 2 else "image_uncertain")
        if k == "sexual" and risk >= 0.40:
            evidence.append("visual_classifier")
        supported = (
            (k in direct and direct[k] != "ambiguous")
            or (k in inferred and inferred[k] != "ambiguous")
            or k in flags
            or (k == "sexual" and risk >= 0.40)
        )
        definite = (direct.get(k) in ("term", "masked") and reliable) or (
            level == 2 and supported
        )
        if definite and k in CORE:
            reasons.append(k)
        elif evidence:
            hold.add(k)
        states[k] = {
            "state": "present"
            if definite
            else "unsure"
            if evidence or not valid
            else "absent",
            "evidence": evidence,
        }
    return {
        "id": row["id"],
        "sha256": row["sha256"],
        "version": VERSION,
        "adult": True if reasons else None,
        "adult_evidence": sorted(reasons) or None,
        "review": sorted(hold) if hold and not reasons else None,
        "visible": not reasons and not hold,
        "categories": states,
    }
