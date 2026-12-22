"""Exercise the local RU/EN viewer against a temporary synthetic catalogue."""

import io
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from experiments.quality import translation_view as view


class TranslationViewTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.study, self.pairs = root / "study", root / "pairs"
        self.study.mkdir()
        self.pairs.mkdir()
        self.enterContext(
            patch.multiple(view, RESULTS=root, STUDY=self.study, PAIRS=self.pairs)
        )
        self.client = self.enterContext(
            TestClient(view.app, base_url="http://127.0.0.1:8745")
        )

    def pair(self, key, *, topic="Пример", prompt="Круг", translation="Circle"):
        original = {
            "topic": topic,
            "prompt": prompt,
            "caption": "Тест",
            "key": "private-key",
        }
        translated = {
            "prompt": prompt,
            "translation": translation,
            "score": "private-score",
        }
        (self.study / f"{key}.json").write_text(json.dumps(original))
        (self.pairs / f"{key}.json").write_text(json.dumps(translated))
        for i, suffix in enumerate(("ru-bg", "en-bg", "ru", "en"), 1):
            image = io.BytesIO()
            Image.new("RGB", (2, 2), (i, int(key), 0)).save(image, "PNG")
            (self.pairs / f"{key}-{suffix}.png").write_bytes(image.getvalue())

    def listing(self, response=None):
        if response is None:
            response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("private-key", response.text)
        self.assertNotIn("private-score", response.text)
        block = re.search(
            r'<script [^>]*id="pairs"[^>]*>(.*?)</script>', response.text, re.DOTALL
        )
        self.assertIsNotNone(block)
        return json.loads(block[1])

    def test_only_public_fields_and_prioritized_complete_pairs(self):
        self.assertEqual(self.listing(), [])
        for key in ("01", "09", "20", "11", "06", "21"):
            self.pair(key)
        rows = self.listing()
        self.assertEqual([r["id"] for r in rows], ["06", "09", "11", "01", "20"])
        self.assertEqual(
            rows[0],
            {
                "id": "06",
                "topic": "Пример",
                "ru": "Круг",
                "en": "Circle",
                "caption": "Тест",
            },
        )
        for path in self.pairs.glob("06-*.png"):
            response = self.client.get("/images/" + path.name)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, path.read_bytes())
            self.assertEqual(response.headers["content-type"], "image/png")
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(response.headers["x-content-type-options"], "nosniff")
            self.assertEqual(
                response.headers["cross-origin-resource-policy"], "same-origin"
            )

    def test_invalid_missing_or_unrelated_metadata_is_excluded(self):
        for key in ("01", "02", "03", "04", "05", "06", "07"):
            self.pair(key)
        (self.study / "01.json").unlink()
        (self.pairs / "02.json").unlink()
        (self.study / "03.json").write_text('{"topic":')
        (self.pairs / "04.json").write_bytes(b"\xff")
        (self.study / "05.json").write_text('{"topic":"x","prompt":"Круг","caption":0}')
        (self.pairs / "06.json").write_text('{"prompt":"Other","translation":"Circle"}')
        (self.pairs / "07.json").write_text("null")
        self.pair("08", translation="  ")
        self.pair("09", prompt="")
        self.pair("10", topic=" ")
        self.pair("11")
        self.assertEqual([r["id"] for r in self.listing()], ["11"])

    def test_incomplete_png_is_neither_listed_nor_served_until_complete(self):
        self.pair("01")
        for path in self.pairs.glob("*.png"):
            data = path.read_bytes()
            path.unlink()
            self.assertEqual(self.listing(), [])
            for stub in (b"", data[:8], data[:-1], b"bad" + data[3:]):
                path.write_bytes(stub)
                self.assertEqual(self.listing(), [])
                self.assertEqual(
                    self.client.get("/images/" + path.name).status_code, 404
                )
            path.write_bytes(data)
        self.assertEqual(len(self.listing()), 1)

    def test_symlinks_are_excluded_even_when_their_targets_are_valid(self):
        for key in ("01", "02", "03", "04"):
            self.pair(key)
        for file in (
            self.study / "01.json",
            self.pairs / "02.json",
            self.pairs / "03-ru.png",
        ):
            target = file.rename(file.with_suffix(".original"))
            file.symlink_to(target)
        self.assertEqual([r["id"] for r in self.listing()], ["04"])
        self.assertEqual(self.client.get("/images/03-ru.png").status_code, 404)

    def test_only_known_hosts_and_read_only_routes(self):
        self.pair("01")
        self.pair("00")
        self.pair("21")
        png = self.pairs / "01-ru.png"
        data = png.read_bytes()
        (self.pairs / "other.png").write_bytes(data)
        for path in ("/", "/images/01-ru.png"):
            for host, status in (("localhost:8745", 200), ("outside.invalid", 400)):
                response = self.client.get(path, headers={"Host": host})
                self.assertEqual(response.status_code, status)
            for method in ("POST", "PUT", "DELETE", "PATCH"):
                self.assertEqual(self.client.request(method, path).status_code, 405)
        self.assertEqual(png.read_bytes(), data)
        for path in (
            "/docs",
            "/redoc",
            "/openapi.json",
            "/images/01.json",
            "/images/00-ru.png",
            "/images/21-en-bg.png",
            "/images/other.png",
            "/images/01-ru.png/",
            "/images/..%2Fstudy%2F01.json",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_script_data_is_escaped_without_altering_display_text(self):
        text = '</script><b id="marker">Тест & "текст"</b>'
        self.pair("06", topic=text, prompt=text, translation=text)
        response = self.client.get("/")
        self.assertNotIn('<b id="marker">', response.text)
        self.assertEqual(response.text.count("</script>"), 2)
        row = self.listing(response)[0]
        self.assertEqual([row[k] for k in ("topic", "ru", "en")], [text] * 3)
        policy = response.headers["content-security-policy"]
        self.assertIn("default-src 'none'", policy)
        self.assertIn("frame-ancestors 'none'", policy)
        self.assertNotIn("'unsafe-inline'", policy)
        nonce = re.search(r"script-src 'nonce-([^']+)'", policy)[1]
        self.assertIn(f'<script nonce="{nonce}">', response.text)
        self.assertNotIn(nonce, self.client.get("/").text)
