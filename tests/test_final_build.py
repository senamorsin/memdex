"""Small synthetic four-source releases. No local images, services or votes required."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from experiments.quality import final_build as build
from experiments.quality import final_editorial as editorial
from experiments.quality import final_screen as screen


class SelectionTests(unittest.TestCase):
    def test_keywords_only_request_a_visual_classification(self):
        routes = editorial.topics(
            {
                1: ("ru", "контрольная работа"),
                2: ("en", "at work"),
                3: ("en", "happy birthday"),
            }
        )
        self.assertEqual(routes, {2: "office", 3: "wish"})
        self.assertEqual(editorial.decisions(routes, {2: -1, 3: -1}), {})
        for text in ("@memachh", "Мемач"):
            self.assertTrue(editorial.memach_credit({"ocr_blocks": [{"text": text}]}))
        self.assertFalse(
            editorial.memach_credit({"ocr_blocks": [{"text": "Я сделал мемач"}]})
        )

    def test_protected_copies_survive_editorial_filter(self):
        sources = {
            "a": "base",
            "b": "memachh",
            "c": "dead_cat_part1",
            "d": "nish_memes",
            "e": "memachh",
        }
        groups = build.components(sources, [("a", "b"), ("b", "c"), ("d", "e")])
        reasons = build.resolve(sources, groups, {}, {"e": "brand"}, {"a": "wish"}, {})
        self.assertEqual(
            reasons,
            {
                "a": "wish",
                "b": "editorial_copy",
                "c": "selected",
                "d": "selected",
                "e": "watermark",
            },
        )
        for protected in ("c", "d"):
            with self.assertRaises(ValueError):
                build.resolve(sources, groups, {}, {}, {protected: "wish"}, {})
        self.assertEqual(
            build.source({"sources": ["memachh", "dead_cat_part1"]}), "dead_cat_part1"
        )

    def test_no_route_around_a_hold(self):
        sources = {
            "a": "base",
            "b": "memachh",
            "c": "nish_memes",
            "d": "dead_cat_part1",
        }
        groups = build.components(sources, [("a", "b"), ("b", "c")])
        for held in "abc":
            reasons = build.resolve(sources, groups, {held: "review"}, {}, {}, {})
            self.assertEqual([k for k, v in reasons.items() if v == "selected"], ["d"])

    def test_prefer_original_ids_then_protected_and_high_resolution(self):
        sources = {
            "a": "base",
            "b": "nish_memes",
            "c": "memachh",
            "d": "dead_cat_part1",
            "e": "memachh",
            "f": "memachh",
        }
        groups = build.components(sources, [("a", "b"), ("c", "d"), ("e", "f")])
        reasons = build.resolve(
            sources,
            groups,
            {},
            {},
            {},
            {"b": 120, "c": 600, "d": 400, "e": 300, "f": 400},
        )
        self.assertEqual(
            {k for k, v in reasons.items() if v == "selected"}, {"a", "d", "f"}
        )

    def test_school_controls_never_become_rejections(self):
        texts = ["в школе контрольная", "на работе", "открытка", "likee", "кот"]
        routes = editorial.topics({k: ("ru", t) for k, t in enumerate(texts)})
        self.assertEqual(routes, {1: "office", 2: "wish", 3: "clip"})
        self.assertEqual(
            editorial.decisions(routes, {1: 0, 2: -0.1, 3: 0.1}), {3: "clip"}
        )
        with self.assertRaises(ValueError):
            editorial.decisions(routes, {1: 0, 2: 0})
        with self.assertRaises(ValueError):
            editorial.decisions(routes, {1: 0, 2: 0, 3: float("nan")})
        with self.assertRaises(ValueError):
            editorial.memach({"a": {"sources": ["memachh", "nish_memes"]}}, [])

    def test_images_are_independent_copies_and_match_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "photo.jpg"
            Image.new("RGB", (16, 16)).save(p)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            row = {
                "sha256": h,
                "sources": ["nish_memes"],
                "image_path": str(p),
                "ocr_raw": None,
                "caption": "Синий фон",
            }
            with patch.object(build.catalogue, "IMAGES", Path(folder) / "copy"):
                result = build.copy_record(row)
                self.assertEqual(result["id"], "ext-" + h)
                dst = Path(result["image_path"])
                self.assertFalse(dst.samefile(p))
                self.assertEqual(p.read_bytes(), dst.read_bytes())
                dst.write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    build.copy_record(row)

    def test_moderation_must_finish_and_match_the_record(self):
        row = {"sha256": "a", "ocr_raw": "текст"}
        decision = {
            "id": "a",
            "fingerprint": screen.key_for(row),
            "levels": "0" * 9,
            "caption": "кот на стуле",
        }
        with (
            patch.object(screen, "precheck", return_value=None),
            patch.object(screen, "decide", return_value={"visible": True}),
        ):
            with self.assertRaises(ValueError):
                build.screen_rows({"a": row}, {}, set())
            with self.assertRaises(ValueError):
                build.screen_rows(
                    {"a": row}, {"a": {**decision, "fingerprint": "old"}}, set()
                )
            self.assertEqual(
                build.screen_rows(
                    {"a": row}, {"a": {**decision, "error": True}}, set()
                ),
                {"a": "incomplete"},
            )
            self.assertEqual(
                build.screen_rows({"a": row}, {"a": decision}, {"a"}), {"a": "previous"}
            )
            self.assertNotIn("caption", row)
            self.assertEqual(build.screen_rows({"a": row}, {"a": decision}, set()), {})
            self.assertEqual(row["caption"], decision["caption"])

    def test_invalid_visual_review_never_means_clear(self):
        def response(data, finish="stop"):
            return {
                "choices": [
                    {"finish_reason": finish, "message": {"content": json.dumps(data)}}
                ]
            }

        clean = {"clear": [], "maybe": [], "caption": "кот за столом"}
        self.assertEqual(screen.parse(response(clean))["levels"], "0" * 9)
        for obj in ({}, {**clean, "maybe": ["unknown"]}, {**clean, "caption": ""}):
            with self.assertRaises(ValueError):
                screen.parse(response(obj))
        with self.assertRaises(ValueError):
            screen.parse(response(clean, "length"))
