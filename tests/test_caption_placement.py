"""Caption legibility and placement on synthetic FLUX-sized backgrounds."""

import io
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageChops

from src.flux_bridge import SIDE, compose
from src.lama import font_path


def striped():
    image = Image.new("RGB", (SIDE, SIDE), "black")
    for x in range(0, SIDE, 28):
        image.paste("white", (x, 0, x + 14, SIDE))
    return image


@unittest.skipUnless(font_path(), "No Cyrillic font installed")
class CaptionPlacementTests(unittest.TestCase):
    def render(self, source, caption, **kwargs):
        raw = io.BytesIO()
        source.save(raw, "PNG")
        screen = Mock()
        result = compose(raw.getvalue(), caption, screen, font_path(), **kwargs)
        screen.assert_called_once()
        with Image.open(io.BytesIO(result.background)) as plain:
            self.assertIsNone(ImageChops.difference(source, plain).getbbox())
        with Image.open(io.BytesIO(result.png)) as meme:
            return ImageChops.difference(source, meme)

    def test_equally_quiet_edges_keep_large_bottom_centered_caption(self):
        delta = self.render(Image.new("RGB", (SIDE, SIDE), "black"), "Доброе утро")
        left, top, right, bottom = delta.getbbox()
        self.assertAlmostEqual(left + right, SIDE, delta=8)
        self.assertGreater(top, SIDE * 0.7)
        self.assertGreater(bottom - top, 48)
        self.assertEqual(delta.getextrema()[0][1], 255)

    def test_crowded_bottom_moves_caption_to_open_top(self):
        image = striped()
        image.paste("white", (0, 0, SIDE, 248))
        delta = self.render(image, "Срочная новость")
        self.assertLessEqual(delta.getbbox()[3], 248)
        self.assertGreater(delta.getextrema()[0][1], 220)

    def test_rewraps_text_in_a_clear_corner_without_covering_detail(self):
        for region in ((0, 0, 466, 224), (302, 0, SIDE, 224), (0, 542, 466, SIDE)):
            with self.subTest(region=region):
                image = striped()
                image.paste("white", region)
                delta = self.render(image, "Очень важное собрание началось.")
                left, top, right, bottom = delta.getbbox()
                self.assertGreater(right - left, 240)
                self.assertGreater(bottom - top, 90)
                delta.paste("black", region)
                self.assertIsNone(delta.getbbox())

    @patch("src.flux_bridge._caption_space")
    def test_explicit_lines_and_reserved_pose_bands_keep_their_positions(self, space):
        image = Image.new("RGB", (SIDE, SIDE), "white")
        delta = self.render(image, "Сверху\nСнизу")
        self.assertIsNotNone(delta.crop((0, 0, SIDE, 242)).getbbox())
        self.assertIsNotNone(delta.crop((0, SIDE - 242, SIDE, SIDE)).getbbox())
        delta = self.render(image, "Подпись", full_body=True)
        self.assertGreaterEqual(delta.getbbox()[1], SIDE - 128)
        space.assert_not_called()
