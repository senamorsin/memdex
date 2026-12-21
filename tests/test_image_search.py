"""CPU-only image retrieval on a synthetic, screened catalogue."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from src import api, image_search
from src.facets import Catalogue
from src.image_search import ImageIndex


def encode(image, fmt="PNG", **kwargs):
    file = io.BytesIO()
    image.save(file, fmt, **kwargs)
    return file.getvalue()


class ImageSearchTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(image_search, "ROOT", root))
        self.photo = Image.new("RGB", (192, 120), "navy")
        ImageDraw.Draw(self.photo).ellipse((20, 40, 100, 100), fill="red")
        exif = Image.Exif()
        exif[274] = 6
        examples = {
            "blue": encode(self.photo),
            "red": encode(Image.new("RGB", self.photo.size, "red")),
            "turned": encode(self.photo, "JPEG", exif=exif),
            "held": encode(self.photo),
        }
        records, cleared = {}, {}
        for key, data in examples.items():
            path = root / key
            path.write_bytes(data)
            records[key] = {"id": key, "image_path": str(path)}
            if key != "held":
                cleared[key] = hashlib.sha256(data).hexdigest()
        self.engine = engine = object.__new__(api.Search)
        engine.catalogue = Catalogue(None, records, cleared=cleared)
        engine.cleared = cleared
        engine.records = records
        self.public = engine.catalogue.items

    def http_client(self):
        engine = self.engine
        engine.meta = {"scope": "validation", "model": "demo"}
        engine.cpu = True
        engine.hybrid = engine.reranker = None
        engine.visual = {}
        engine.vec = {}
        engine.prepare_search()
        self.addCleanup(engine.adaptive.close)
        self.enterContext(patch.object(api.app.state, "search", engine, create=True))
        self.log = Mock()
        self.enterContext(
            patch.object(api.app.state, "search_log", self.log, create=True)
        )
        client = TestClient(api.app)
        self.addCleanup(client.close)
        return client

    def test_age_modes_are_isolated_across_cached_routes(self):
        engine = self.engine
        engine.age_hashes = {"red": engine.cleared.pop("red")}
        engine.catalogue = Catalogue(None, engine.records, cleared=engine.cleared,
                                     age_only=engine.age_hashes)
        engine.catalogue.age_items["red"]["mood"] = ["Тест"]
        engine._rank = lambda *args: ["held", "red", "blue"]
        client = self.http_client()
        self.addCleanup(engine.adult_view.adaptive.close)
        for choice in (None, "adult", "under18", "invalid", "adult", None):
            client.cookies.clear()
            if choice:
                client.cookies.set("memdex_age", choice)
            adult = choice == "adult"
            for path in ("/image/", "/thumbnail/", "/api/meme/"):
                self.assertEqual(client.get(path + "red").status_code, 200 if adult else 404)
                self.assertEqual(client.get(path + "held").status_code, 404)
            for grid in (0, 1):
                result = client.get(f"/api/search?q=test&grid={grid}").json()["items"]
                self.assertEqual([r["id"] for r in result], ["red", "blue"] if adult else ["blue"])
                if adult:
                    self.assertTrue(result[0]["facets"]["adult"])
            self.assertEqual(client.get("/api/info").json()["count"], 3 if adult else 2)
            tag = client.get("/api/tag", params={"kind": "mood", "value": "Тест"}).json()
            self.assertEqual(tag["total"], int(adult))
            found = client.post("/api/search/image", content=encode(self.photo),
                                headers={"content-type": "image/png"}).json()["items"]
            self.assertEqual("red" in {r["id"] for r in found}, adult)

    def test_http_upload_public_only_and_not_logged(self):
        self.engine.catalogue.groups["emotion", "Восторг"] = ["red"]
        client = self.http_client()
        self.assertTrue(client.get("/api/info").json()["image_upload"])
        data = encode(self.photo, "JPEG")
        headers = {"Content-Type": "image/jpeg"}
        with patch("src.previews.metadata", side_effect=AssertionError):
            for emotion, expected in [(None, "blue"), ("Восторг", "red")]:
                params = {"k": 1}
                if emotion:
                    params["emotion"] = emotion
                res = client.post(
                    "/api/search/image", params=params, headers=headers, content=data
                )
                self.assertEqual(res.status_code, 200)
                self.assertIn("no-store", res.headers["cache-control"])
                (item,) = res.json()["items"]
                self.assertEqual(item["id"], expected)
                self.assertNotIn("image_path", item)
                self.assertEqual((item["width"], item["height"]), self.photo.size)
        response = client.post("/api/search/image", headers=headers, content=data)
        self.assertCountEqual(
            [row["id"] for row in response.json()["items"]], self.public
        )
        self.assertEqual(self.log.mock_calls, [])

    def test_http_errors_and_missing_index(self):
        client = self.http_client()
        path = "/api/search/image"
        headers = {"Content-Type": "image/png"}
        image = encode(self.photo)
        self.assertEqual(client.post(path, content=image).status_code, 415)
        self.assertEqual(
            client.post(path, headers=headers, content=b"bad").status_code, 422
        )
        with patch.object(api, "MAX_BYTES", len(image) - 1):
            self.assertEqual(
                client.post(path, headers=headers, content=image).status_code, 413
            )
        self.engine.image_index = None
        self.assertFalse(client.get("/api/info").json()["image_upload"])
        self.assertEqual(
            client.post(path, headers=headers, content=image).status_code, 503
        )
        self.assertEqual(self.log.mock_calls, [])

    def test_resize_reencode_orientation_and_filters(self):
        index = ImageIndex.load(self.engine, "validation")
        resized = self.photo.resize((64, 40))
        query = encode(resized, "JPEG", quality=60)
        self.assertEqual(index.search(query, 1, self.public), ["blue"])
        rotated = encode(resized.transpose(Image.Transpose.ROTATE_270), "WEBP")
        self.assertEqual(index.search(rotated, 1, self.public), ["turned"])
        self.assertEqual(index.sizes["turned"], (120, 192))
        self.assertEqual(index.sizes["blue"], (192, 120))
        self.assertEqual(index.search(query, 1, {"red"}), ["red"])
        self.assertEqual(index.search(query, 5, set()), [])
        self.assertCountEqual(
            index.search(query, 10, set(self.engine.records)), list(self.public)
        )
        self.public.pop("blue")
        self.assertNotIn("blue", index.search(query, 3, self.public))

    def test_bad_uploads_and_animation(self):
        index = ImageIndex.load(self.engine, "validation")
        animation = encode(
            self.photo,
            "PNG",
            save_all=True,
            append_images=[Image.new("RGB", self.photo.size, "red")],
        )
        for data in [
            b"",
            b"broken image",
            encode(self.photo, "GIF"),
            encode(self.photo, "JPEG")[:100],
            animation,
            encode(Image.new("1", (8193, 10))),
            bytes(image_search.MAX_BYTES + 1),
        ]:
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                index.search(data, 10, self.public)
        with (
            patch.object(image_search, "MAX_PIXELS", 500),
            self.assertRaises(ValueError),
        ):
            index.search(encode(self.photo), 1, self.public)

    def test_cache_binds_dimensions_and_features_to_current_approval(self):
        self.enterContext(patch.object(image_search, "IN_MEMORY_LIMIT", 0))
        self.assertIsNone(ImageIndex.load(self.engine, "full"))
        target = image_search.build(self.engine, "full")
        with patch("src.previews.read", side_effect=AssertionError):
            index = ImageIndex.load(self.engine, "full")
        self.assertEqual(index.sizes["turned"], (120, 192))
        self.assertEqual(index.search(encode(self.photo), 1, self.public), ["blue"])
        self.engine.cleared["blue"] = "0" * 64
        with self.assertLogs(level="WARNING"):
            self.assertIsNone(ImageIndex.load(self.engine, "full"))
        with self.assertRaises(ValueError):
            image_search.build(self.engine, "full")
        target.write_bytes(b"corrupt")
        with self.assertLogs(level="WARNING"):
            self.assertIsNone(ImageIndex.load(self.engine, "full"))
