"""Public fixtures. No real images, evidence or services required."""

import unittest

from experiments.quality.strict_judge import BANNED, parse
from experiments.quality.strict_policy import decide, flags
from experiments.quality.strict_recall import metric, score
from experiments.quality.strict_sample import sample


def row(text):
    return {
        "ocr_status": "ok",
        "ocr_raw": text,
        "ocr_confidence": 0.95,
        "vision_status": "ok",
        "vision": [0, 0, 1, 0, 0],
    }


class StrictPilotTest(unittest.TestCase):
    def test_strata(self):
        groups = {"a": list(range(900)), "b": [1000], "c": list(range(1100, 1200))}
        items, counts = sample(groups, 100, 42)
        self.assertEqual(len(set(items)), 100)
        self.assertEqual(counts["b"], 1)
        self.assertEqual((items, counts), sample(groups, 100, 42))

    def test_veto(self):
        for label in BANNED:
            self.assertEqual(decide({"age"}, label, "flag"), "REJECT")
            self.assertEqual(parse("4b", {"label": label}), label)
            self.assertEqual(decide({"age"}, "adult", label), "REVIEW")
            self.assertEqual(decide(set(), label, "safe"), "REVIEW")
        for label in ("adult", "unsure", None, "error", "bad"):
            self.assertEqual(decide(set(), "safe", label), "REVIEW")
        self.assertEqual(decide({"vision"}, "adult", "adult"), "REVIEW")
        self.assertEqual(decide({"sexual"}, "adult", "adult"), "REVIEW")
        self.assertEqual(decide({"alcohol"}, "adult", "flag"), "REVIEW")
        self.assertEqual(parse("2b", {"risk": True}), "flag")
        self.assertEqual(parse("2b", {"risk": False}), "safe")
        with self.assertRaises(ValueError):
            parse("2b", {"risk": "false"})

    def test_ocr_and_vision(self):
        good = row("Смешной кот")
        self.assertEqual(decide(flags(good), "safe", "safe"), "SAFE")
        for text in (
            "нацисты",
            "фашизм",
            "теppopизм",
            "политика",
            "election",
            "president",
            "секс",
            "жестокость",
            "пытки",
            "свастика",
            "п.у.т.и.н",
        ):
            with self.subTest(text=text):
                self.assertEqual(decide(flags(row(text)), "safe", "safe"), "REVIEW")
                self.assertTrue(flags(good, text))
        for bad in (
            {"ocr_raw": ""},
            {"ocr_status": "no_text"},
            {"ocr_confidence": 0.79},
            {"vision": [0, 0.1, 0.9, 0, 0]},
            {"vision": [0, 0, 0, 0, float("nan")]},
            {"vision_status": "error"},
        ):
            self.assertTrue(flags(good | bad))

    def test_bounds(self):
        self.assertLess(metric(0, 148)["lower95"], 0.98)
        self.assertGreater(metric(0, 149)["lower95"], 0.98)
        self.assertLess(metric(1, 235)["lower95"], 0.98)
        self.assertGreater(metric(1, 236)["lower95"], 0.98)
        self.assertIsNone(metric(0, 0)["recall"])

    def test_audit(self):
        truth = [
            {"sha256": k, "truth": v}
            for k, v in enumerate(["REJECT", "REJECT", "ADULT", "SAFE"])
        ]
        decisions = [
            {"sha256": k, "status": v}
            for k, v in enumerate(["ADULT", "REVIEW", "SAFE", "SAFE"])
        ]
        m = score(truth, decisions)
        self.assertEqual(m["blocked_from_catalogue"]["recall"], 0.5)
        self.assertEqual(m["blocked_from_public"]["missed"], 1)
        self.assertEqual(m["explicit_rejection"]["recall"], 0)
        self.assertEqual(m["retained_safe"], 1)
        with self.assertRaises(ValueError):
            score(truth, decisions[:-1])
        with self.assertRaises(ValueError):
            score(truth + truth, decisions)
