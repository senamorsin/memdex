"""Verify the model's face input without downloading the portrait."""

import io
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

from src import generation_references as refs


class StandingGuideTests(unittest.TestCase):
    def test_isolated_figure_keeps_its_stance_without_facial_details(self):
        image = Image.new("RGB", (213, 320), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((91, 12, 118, 53), fill="#cfad88")
        draw.point((100, 30), fill="black")
        draw.rectangle((65, 53, 147, 177), fill="#796854")
        draw.rectangle((70, 178, 94, 311), fill="#273441")
        draw.rectangle((120, 178, 144, 311), fill="#273441")
        raw = refs.standing_guide(image)
        with Image.open(io.BytesIO(raw)) as guide:
            self.assertEqual(guide.size, image.size)
            self.assertGreater(guide.convert("L").getpixel((100, 30)), 120)
            self.assertLess(guide.convert("L").getpixel((80, 295)), 80)
            self.assertGreater(guide.convert("L").getpixel((105, 295)), 245)
        self.assertIsNone(refs.standing_guide(image.crop((0, 0, 213, 140))))
        self.assertIsNone(refs.standing_guide(Image.new("RGB", image.size, "white")))
        draw.rectangle((70, 178, 144, 311), fill="black")
        self.assertIsNone(refs.standing_guide(image))


class FacePortraitTests(unittest.TestCase):
    def setUp(self):
        refs.face_portrait.cache_clear()
        self.addCleanup(refs.face_portrait.cache_clear)

    def test_levels_eyes_and_excludes_torso(self):
        # Mark the eyes, wall and lower part of the jacket in the HSE frame.
        original = Image.new("RGB", (768, 768), "white")
        draw = ImageDraw.Draw(original)
        for eye in ((345, 360), (455, 315)):
            draw.circle(eye, 8, fill="black")
        # Inside the crop but outside the head outline after rotation.
        draw.rectangle((115, 190, 145, 215), fill="red")
        draw.rectangle((0, 690, 767, 767), fill="red")
        buf = io.BytesIO()
        original.save(buf, "JPEG", quality=96)
        with patch.object(refs, "portrait", return_value=buf.getvalue()) as source:
            data = refs.face_portrait()
            self.assertEqual(refs.face_portrait(), data)
            source.assert_called_once_with()
            small = refs.face_portrait(full_body=True)
            with Image.open(io.BytesIO(small)) as face:
                self.assertEqual(face.size, (112, 128))
            self.assertEqual(refs.face_portrait(), data)

        self.assertLessEqual(len(data), refs.MAX_BYTES)
        with Image.open(io.BytesIO(data)) as face:
            self.assertEqual(face.format, "JPEG")
            self.assertEqual(face.size, (462, 528))
            self.assertEqual(face.mode, "RGB")
            for x in (192, 310):
                self.assertLess(max(face.getpixel((x, 274))), 30)
            red = ImageChops.subtract(face.getchannel("R"), face.getchannel("G"))
            self.assertLess(red.getextrema()[1], 20)

    def test_does_not_bypass_portrait_verification(self):
        with (
            patch.object(refs, "portrait", side_effect=ValueError("Invalid hash")),
            self.assertRaisesRegex(ValueError, "Invalid hash"),
        ):
            refs.face_portrait()

    def test_rejects_an_unexpected_source_size(self):
        buf = io.BytesIO()
        Image.new("RGB", (512, 512)).save(buf, "JPEG")
        with (
            patch.object(refs, "portrait", return_value=buf.getvalue()),
            self.assertRaisesRegex(ValueError, "dimensions"),
        ):
            refs.face_portrait()
