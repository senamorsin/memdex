"""Small regression fixtures for the experimental moderation policy."""

import unittest

from src.content_filter import CATEGORIES, classify_content, text_signals
from src.post_screen import additional_signals, restrict


def fixture():
    item = {
        "id": "item",
        "sha256": "a" * 64,
        "ocr_status": "ok",
        "ocr_confidence": 0.96,
        "ocr_raw": "Обычная открытка",
        "vlm_status": "ok",
        "safety_labels": {"flags": []},
    }
    prior = {"id": "item", "risk_score": 0.001, "adult": None, "review": None}
    vision = {
        "id": "item",
        "sha256": item["sha256"],
        "ok": True,
        **dict.fromkeys(CATEGORIES, 0),
    }
    return item, prior, vision


class FilterTest(unittest.TestCase):
    def test_post_audit_signals_cannot_change_sealed_decisions(self):
        cleared = classify_content(*fixture())
        for caption in ("учёба", "небоскрёб", "всё бывает", "мой кот", "roasted nuts"):
            self.assertEqual(additional_signals(caption), {})
            self.assertTrue(restrict(cleared, caption)["visible"])
        for caption in ("проёб", "подъёб", "долбоёбом", "проеб", "трубоёб"):
            flagged = restrict(cleared, caption)
            self.assertEqual(flagged["review"], ["profanity"])
            self.assertIsNone(flagged["adult"])
            self.assertFalse(flagged["visible"])
            self.assertIs(restrict(flagged, "погода"), flagged)
        ambiguity = restrict(cleared, "your nuts")
        self.assertEqual(ambiguity["review"], ["sexual"])
        audit = restrict(cleared, "погода", ["violence"])
        self.assertEqual(audit["categories"]["violence"]["evidence"], ["ocr_audit"])
        self.assertTrue(cleared["visible"])
        self.assertFalse(cleared["categories"]["profanity"]["evidence"])
        with self.assertRaises(ValueError):
            restrict(cleared, "", ["bad"])

    def test_false_friends(self):
        for caption in [
            "Я купил себе хлеба",
            "вебинар о веб-камерах",
            "героиня комикса",
            "член команды",
            "перестрахуйся",
            "сексизм",
            "возьми буханку хлеба",
            "себестоимость обеда",
            "виноГрад",
            "забег на 18 + 5 километров",
            "Е.А. Смирнов",
            "Субботник",
            "снег и осень",
            "Penistone",
            "therapist",
            "Class dismissed",
            "Scunthorpe",
            "деньги и видеоигры",
            "Страхуй на тренировке",
        ]:
            with self.subTest(caption=caption):
                self.assertEqual(text_signals(caption), {})
                item, prior, vision = fixture()
                item["ocr_raw"] = caption
                self.assertTrue(classify_content(item, prior, vision)["visible"])

    def test_core_signals_and_obfuscation(self):
        for category, cases in {
            "profanity": [
                "бл*ть",
                "х*й",
                "х.у.й",
                "п#здец",
                "п и з д е ц",
                "f*ck",
                "f.u.c.k",
                "sh*t",
                "нaхyй",
            ],
            "sexual": [
                "интимная шутка",
                "се\u200bкс",
                "cекc",
                "п*рно",
                "s*x",
                "sexual joke",
                "nude",
            ],
            "drugs": [
                "наркотики",
                "нaркoтики",
                "н а р к о т и к и",
                "к*каин",
                "cocaine",
                "heroin",
            ],
        }.items():
            for caption in cases:
                with self.subTest(caption=caption):
                    item, prior, vision = fixture()
                    r = classify_content(dict(item, ocr_raw=caption), prior, vision)
                    self.assertTrue(r["adult"])
                    self.assertFalse(r["visible"])
                    self.assertIn(category, r["adult_evidence"])
                    self.assertEqual(r["categories"][category]["state"], "present")

    def test_secondary_categories_are_held(self):
        for key, text in [
            ("alcohol", "алкоголь"),
            ("tobacco", "в е й п"),
            ("gambling", "казино"),
            ("hate", "расизм"),
            ("selfharm", "самоповреждение"),
            ("violence", "насилие и убийства"),
        ]:
            with self.subTest(category=key):
                item, prior, vision = fixture()
                r = classify_content(dict(item, ocr_raw=text), prior, vision)
                self.assertFalse(r["visible"])
                self.assertIsNone(r["adult"])
                self.assertIn(key, r["review"])

    def test_do_not_upgrade_a_single_model_guess(self):
        item, prior, vision = fixture()
        for level in (1, 2):
            r = classify_content(item, prior, dict(vision, sexual=level))
            self.assertEqual(r["categories"]["sexual"]["state"], "unsure")
            self.assertIsNone(r["adult"])
            self.assertFalse(r["visible"])
        r = classify_content(dict(item, meaning="сексуальная шутка"), prior, vision)
        self.assertIsNone(r["adult"])
        self.assertIn("sexual", r["review"])
        r = classify_content(
            dict(item, meaning="сексуальная шутка"), prior, dict(vision, sexual=2)
        )
        self.assertTrue(r["adult"])
        self.assertIn("sexual", r["adult_evidence"])

    def test_integrity_errors_and_prior_holds(self):
        item, prior, vision = fixture()
        for broken in [
            None,
            {},
            dict(vision, id="other"),
            dict(vision, sha256="b" * 64),
            dict(vision, ok=False),
            dict(vision, sexual=True),
            dict(vision, profanity=-1),
        ]:
            r = classify_content(item, prior, broken)
            self.assertIn("visual_judge_error", r["review"])
            self.assertFalse(r["visible"])
        for bad in [
            dict(prior, adult=True),
            dict(prior, review=["old"]),
            dict(prior, risk_score=0.6),
            dict(prior, risk_score=None),
            dict(prior, risk_score=float("nan")),
        ]:
            self.assertFalse(classify_content(item, bad, vision)["visible"])
        for bad in [
            dict(item, ocr_status="failed"),
            dict(item, vlm_status="error"),
            dict(item, ocr_confidence=0.22),
            dict(item, ocr_raw=""),
        ]:
            self.assertFalse(classify_content(bad, prior, vision)["visible"])
        r = classify_content(
            dict(item, ocr_status="no_text", ocr_raw=None), prior, vision
        )
        self.assertTrue(r["visible"])
        with self.assertRaises(ValueError):
            classify_content(item, dict(prior, id="other"), vision)

    def test_uncertain_ocr_and_age(self):
        item, prior, vision = fixture()
        r = classify_content(
            dict(item, ocr_raw="18+", ocr_confidence=0.5), prior, vision
        )
        self.assertIsNone(r["adult"])
        self.assertIn("age_marker", r["review"])
        r = classify_content(dict(item, ocr_raw="18+"), prior, vision)
        self.assertTrue(r["adult"])
        r = classify_content(
            dict(item, ocr_raw="наркотики", ocr_confidence=0.6), prior, vision
        )
        self.assertIsNone(r["adult"])
        self.assertIn("drugs", r["review"])

    def test_taste_never_changes_visibility(self):
        item, prior, vision = fixture()
        for text in ("Привет", "наркотики", "рулетка"):
            row = dict(item, ocr_raw=text)
            out = classify_content(row, prior, vision)
            for x in [-30, 0, 100]:
                self.assertEqual(
                    out,
                    classify_content(
                        dict(row, both=x, funny=x, current=x), prior, vision
                    ),
                )
