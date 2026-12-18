"""Small offline regression tests for corpus preparation."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image, ImageDraw

from src import corpus


class CorpusTests(unittest.TestCase):
    def test_metadata_without_pixels(self):
        blob = b'id=MagickCache\nquantum-depth=8\n'
        row = corpus.decode((dict(size=len(blob)), blob))
        self.assertEqual(corpus.deduplicate([row]), [])
        self.assertEqual(row['status'], 'decode_error')
        self.assertIn('metadata', row['error'])

    def test_incomplete_chunk(self):
        with tempfile.TemporaryDirectory() as root:
            data = BytesIO()
            with ZipFile(data, 'w', compression=ZIP_DEFLATED) as z:
                z.writestr('folder/', b'')
                z.writestr('folder/first', b'x' * 5)
                z.writestr('folder/second', b'y' * 11)
                boundary = z.infolist()[-1].header_offset + 8
            path = Path(root) / 'x.zip'
            pieces = path.with_suffix('.zip.parts')
            pieces.mkdir()
            (pieces / '000000000000').write_bytes(data.getvalue()[:boundary])
            self.assertEqual(list(corpus.prefix(path)), [('folder/first', b'xxxxx')])
            (pieces / f'{boundary:012d}').write_bytes(data.getvalue()[boundary:])
            path.write_bytes(data.getvalue())
            self.assertEqual(list(corpus.prefix(path)), list(corpus.entries(path)))

    def test_sha_and_phash(self):
        with tempfile.TemporaryDirectory() as root, patch.object(corpus, 'DIR', Path(root)):
            def row(value, altered=False):
                im = Image.new('RGB', (250, 250), (value, value, value))
                if altered:
                    ImageDraw.Draw(im).text((40, 100), 'different joke', fill='black')
                buf = BytesIO()
                im.save(buf, format='PNG')
                return corpus.decode((dict(size=buf.tell()), buf.getvalue()))

            rows = [row(210), row(210), row(211), row(210, altered=True),
                    corpus.decode(({'size': 0}, b''))]
            rows[2]['phash'] = f"{int(rows[0]['phash'], 16) ^ 0x8000001000400001:016x}"
            rows[3]['phash'] = rows[0]['phash']  # Simulate a template hash collision.
            self.assertEqual(corpus.deduplicate(rows), [rows[0], rows[3]])
            self.assertEqual([r['status'] for r in rows],
                             ['kept', 'sha256', 'phash', 'kept', 'empty_source'])
            self.assertEqual(rows[1]['canonical_id'], rows[0]['id'])
            self.assertEqual(rows[2]['canonical_id'], rows[0]['id'])


if __name__ == '__main__':
    unittest.main()
