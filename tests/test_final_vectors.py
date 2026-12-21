"""Local synthetic checkpoints only. Every encoder and child process is mocked."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality import final_vectors as fv


def unit(model, *columns):
    result = np.zeros((len(columns), fv.WIDTH[model]), np.float32)
    result[np.arange(len(columns)), list(columns)] = 1
    return result


class FinalVectors(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(fv, "ROOT", self.home / "sources"))
        self.factory = self.enterContext(patch.object(fv, "Encoder"))
        self.enc = self.factory.return_value
        self.rows = []
        for i in range(5):
            image = self.home / f"image{i}"
            image.write_bytes(bytes([i]))
            self.rows.append(
                {
                    "id": f"new{i}",
                    "sha256": fv.digest(image),
                    "image_path": str(image),
                    "ocr_raw": f"Текст {i}",
                    "caption": None,
                    "meaning": None,
                }
            )
        self.manifest()

    def manifest(self):
        pq.write_table(pa.Table.from_pylist(self.rows), self.home / "extra.parquet")

    def source(self, name, model, *indices):
        base = fv.ROOT / name
        base.mkdir(parents=True)
        rows = [dict(self.rows[i], id=f"old{i}") for i in indices]
        for field in ("images", "ocr"):
            pq.write_table(pa.Table.from_pylist(rows), base / (field + ".parquet"))
        stem = "mistral_image" if model == "mistral" else model + "_ocr"
        np.savez(
            base / (stem + ".npz"),
            ids=[r["id"] for r in rows[::-1]],
            X=unit(model, *indices[::-1]),
        )

    def test_hash_join_all_sources_reordered_ids_and_changed_bytes(self):
        image = self.home / "image5"
        image.write_bytes(b"last")
        self.rows.append(
            dict(
                self.rows[0], id="new5", sha256=fv.digest(image), image_path=str(image)
            )
        )
        self.manifest()
        for i, folder in enumerate(fv.SOURCES):
            self.source(folder, "mistral", i, 5)
        fv.build("mistral", self.home)
        actual = np.load(self.home / "mistral.npy")
        np.testing.assert_array_equal(actual, unit("mistral", *range(6)))
        self.factory.assert_not_called()
        Path(self.rows[1]["image_path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            fv.build("mistral", self.home)

    def test_exact_ocr_and_first_nonblank_fallback(self):
        self.source("expanded", "nf4", 0, 1, 2, 3, 4)
        self.rows[1]["ocr_raw"] = "текст 1"
        self.rows[2].update(ocr_raw="   ", caption="  Ёж ", meaning="второе")
        self.rows[3].update(ocr_raw=None, caption="", meaning="Смысл")
        self.manifest()
        self.enc.encode.return_value = unit("nf4", 6, 7, 8)
        fv.build("nf4", self.home, batch=2)
        self.enc.encode.assert_called_once_with(
            ["текст 1", "еж", "смысл"], query=False, batch=2
        )
        output = np.load(self.home / "nf4.npy")
        np.testing.assert_array_equal(output, unit("nf4", 0, 6, 7, 8, 4))

    def test_description_uses_only_caption_and_separate_checkpoints(self):
        for i, row in enumerate(self.rows):
            row.update(caption=f"   Ёж   {i}", meaning="Дополнение")
        self.manifest()
        for base, dim in (("nf4", 2048), ("bge", 1024)):
            model = base + "_desc"
            self.factory.reset_mock()
            self.enc.encode.return_value = unit(base, *range(5))
            with patch.object(fv, "reuse", side_effect=AssertionError):
                fv.build(model, self.home, batch=3)
            self.factory.assert_called_once_with(base)
            self.enc.encode.assert_called_once_with(
                [f"еж {i}" for i in range(5)], query=False, batch=3
            )
            result = np.load(self.home / (model + ".npy"))
            self.assertEqual(result.shape, (5, dim))
            np.testing.assert_array_equal(result, self.enc.encode.return_value)
            self.assertFalse((self.home / (base + ".npy")).exists())
        self.factory.reset_mock()
        self.rows[0]["ocr_raw"] = "Другой текст"
        self.manifest()
        fv.build("nf4_desc", self.home)
        self.factory.assert_not_called()
        self.rows[0]["caption"] = "Новая подпись"
        self.manifest()
        self.enc.encode.return_value = unit("nf4", *range(5))
        fv.build("nf4_desc", self.home)
        self.factory.assert_called_once_with("nf4")

    def test_blank_description_cannot_silently_duplicate_ocr(self):
        self.rows[0].update(caption="  ", meaning="Дополнение")
        self.manifest()
        with self.assertRaisesRegex(ValueError, "No usable text"):
            fv.build("bge_desc", self.home)
        self.factory.assert_not_called()
        self.assertFalse((self.home / "bge_desc.npy").exists())

    def test_text_batches_reduce_padding_and_preserve_manifest_order(self):
        for row, length in zip(self.rows, [9, 3, 4, 1, 7], strict=True):
            row["ocr_raw"] = "а" * length
        self.manifest()
        self.source("weak", "nf4", 2)
        lengths = []

        def encode(texts, query, batch):
            lengths.extend(map(len, texts))
            return unit("nf4", *map(len, texts))

        self.enc.encode.side_effect = encode
        fv.build("nf4", self.home, block=2, batch=2)
        self.assertEqual(lengths, [1, 3, 7, 9])
        expected = unit("nf4", 9, 3, 2, 1, 7)
        np.testing.assert_array_equal(np.load(self.home / "nf4.npy"), expected)
        self.enc.encode.reset_mock()
        fv.build("nf4", self.home, block=2, batch=2)
        self.enc.encode.assert_not_called()
        np.testing.assert_array_equal(np.load(self.home / "nf4.npy"), expected)

    def test_resume_reject_wrong_shapes_and_invalidate_changed_block(self):
        path = self.home / "bge.npy"
        self.enc.encode.side_effect = [unit("bge", 0, 1), unit("bge", 2)]
        with self.assertRaisesRegex(ValueError, "Invalid bge"):
            fv.build("bge", self.home, block=2)
        self.assertFalse(path.exists())
        self.enc.encode.side_effect = [unit("bge", 2, 3), unit("bge", 4)]
        fv.build("bge", self.home, block=2)
        np.testing.assert_array_equal(np.load(path), unit("bge", *range(5)))
        self.rows[-1]["ocr_raw"] = "Изменение"
        self.manifest()
        self.enc.encode.side_effect = [unit("bge", 9)]
        fv.build("bge", self.home, block=2)
        np.testing.assert_array_equal(np.load(path), unit("bge", 0, 1, 2, 3, 9))

    def test_no_placeholder_or_changed_manifest_publication(self):
        self.rows[0]["ocr_raw"] = None
        self.manifest()
        with self.assertRaisesRegex(ValueError, "No usable text"):
            fv.build("bge", self.home)
        self.assertFalse((self.home / "bge.npy").exists())
        self.factory.assert_not_called()

        def encode(paths, batch):
            self.assertEqual(paths, [r["image_path"] for r in self.rows])
            self.assertEqual(batch, 4)
            self.rows.reverse()
            self.manifest()
            return unit("mistral", *range(5))

        self.enc.encode_images.side_effect = encode
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            fv.build("mistral", self.home)
        self.assertFalse((self.home / "mistral.npy").exists())

    def test_bad_values_are_never_published(self):
        for bad in (0, np.nan, np.inf):
            matrix = unit("nf4", *range(5))
            matrix[0, 0] = bad
            self.enc.encode.return_value = matrix
            with self.assertRaisesRegex(ValueError, "Invalid nf4"):
                fv.build("nf4", self.home)
            self.assertFalse((self.home / "nf4.npy").exists())

    def test_process_per_model(self):
        with patch.object(fv.subprocess, "run") as process:
            fv.main(["all", "--folder", str(self.home), "--batch", "3"])
        self.assertEqual(process.call_count, 5)
        for call, name in zip(process.call_args_list, fv.WIDTH, strict=True):
            cmd = call.args[0]
            self.assertEqual(cmd[3], name)
            self.assertIn(str(self.home), cmd)
            self.assertEqual(cmd[-2:], ["--batch", "3"])
            if name in ("nf4", "nf4_desc"):
                self.assertEqual(
                    call.kwargs["env"]["PYTHONPATH"], str(Path(".nf4-libs").resolve())
                )
            else:
                self.assertNotIn("PYTHONPATH", call.kwargs["env"])
            self.assertTrue(call.kwargs["check"])
        self.factory.assert_not_called()
