"""Use synthetic OCR only. Source text stays unchanged for moderation and display."""

import unittest
from copy import deepcopy

from src.watermarks import clean_caption, repeated_marks


def image(*lines):
    return {
        "ocr_raw": "\n".join(text for text, _ in lines),
        "ocr_blocks": [
            {
                "text": text,
                "polygon": [[10, y], [80, y], [80, y + h], [10, y + h]],
            }
            for y, (text, h) in enumerate(lines, 1)
        ],
    }


class CreditTest(unittest.TestCase):
    def test_learn_small_credit_between_main_lines(self):
        examples = [
            image((f"Заголовок {i}", 45), ("Имя канала", 19), ("Ответ!", 40))
            for i in range(10)
        ]
        original = deepcopy(examples)
        marks = repeated_marks(examples)
        self.assertEqual(len(marks), 1)
        self.assertEqual(clean_caption(examples[1], marks), "Заголовок 1 Ответ!")
        self.assertEqual(examples, original)
        scaled = image(("Проверка.", 120), ("ИМЯ_КАНАЛА", 65))
        self.assertEqual(clean_caption(scaled, marks), "Проверка.")
        heading = image(("Имя канала", 80), ("Подзаголовок", 45))
        self.assertEqual(clean_caption(heading, marks), heading["ocr_raw"])

    def test_keep_recurring_dialogue_and_copies(self):
        copies = [image(("Одинаковый текст", 45), ("Фраза героя", 16))] * 30
        self.assertFalse(repeated_marks(copies))
        dialogue = [
            image((f"Новая история {i}", 42), ("Продолжение", 40), ("Ну?", 10))
            for i in range(10)
        ]
        self.assertFalse(repeated_marks(dialogue))

    def test_remove_small_standalone_addresses_only(self):
        for credit in ("@test_user", "https://example.org/a", "t.me/sample", "abc.ru"):
            with self.subTest(credit):
                row = image(("Подпись!", 50), (credit, 19))
                self.assertEqual(clean_caption(row, set()), "Подпись!")
                mention = image(("Контекст", 50), ("Это " + credit, 19))
                self.assertEqual(clean_caption(mention, set()), mention["ocr_raw"])
                self.assertEqual(clean_caption(image((credit, 20)), set()), credit)

    def test_preserve_raw_when_incomplete(self):
        self.assertEqual(clean_caption({}, set()), "")
        self.assertEqual(clean_caption({"ocr_raw": "Фраза"}, set()), "Фраза")
        row = image(("Заголовок", 40), ("@example", 12))
        row["ocr_raw"] += "\nПропущенная строка"
        self.assertEqual(clean_caption(row, set()), row["ocr_raw"])
        row = image(("Заголовок", 40), ("@example", 12))
        row["ocr_blocks"][1]["polygon"] = None
        self.assertEqual(clean_caption(row, set()), row["ocr_raw"])
