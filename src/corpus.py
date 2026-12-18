"""Build the Drive corpus locally. Run from the repository root."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import batched
import json
from pathlib import Path
import struct
import tempfile
import zipfile
import zlib

import imagehash
import numpy as np
from PIL import Image, ImageOps
import pillow_heif
import pyarrow as pa
import pyarrow.parquet as pq

pillow_heif.register_heif_opener()
DIR = Path('data/full')
ARCHIVES = DIR / 'archives'
FILES = json.loads(Path('experiments/drive.json').read_text())
MAX_SIZE = 80 * 1024**2
MILLION = 1_000_000
# Missing JPEG end markers. Each recovered image was visually checked.
REPAIR_EOI = {
    '8eb8c99ecb0d1e94cc4b392fe49408c4c027072bf919b3fad6a1ecb4f6af2ee9',
    '0518e5a7ecd794c190edcb9f22c12ec76379444517212a6ece5655f00fda34a9',
    'e270eb4ca5afd1981c17a4ceea9da417e546a05acfdff756b446428bdd5a912b',
    'f7628d786fe9d1fc91df5eff3f8a8b3d36c208ac7e92142f15172e57d1df863d',
}


def save(rows, path):
    tmp = path.with_suffix('.tmp')
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression='zstd')
    tmp.replace(path)


def source_map():
    path = DIR / 'drive_files.parquet'
    if not path.exists():
        return {}
    return {(r['member'], r['size']): r['drive_id'] for r in pq.read_table(path).to_pylist()}


def prefix(path):
    """Read only complete local records of a contiguous, unfinished download.

    This is optional for previews, restricted to unencrypted store/deflate
    records with sizes in their headers. Always recheck the finished archive.
    """
    folder = path.with_suffix('.zip.parts')
    position, buf = 0, bytearray()
    while (part := folder / f'{position:012d}').exists():
        try:
            segment = part.read_bytes()
        except FileNotFoundError:  # Assembly just completed.
            break
        position += len(segment)
        buf.extend(segment)
        offset = 0
        while offset + 30 <= len(buf):
            sig, _, flags, method, _, _, crc, packed, size, n, e = struct.unpack_from('<4s5H3I2H', buf, offset)
            if sig != b'PK\x03\x04' or flags & 9 or method not in (0, 8):
                return
            if max(size, packed) > MAX_SIZE:
                raise ValueError(f'Unexpected file size in {path.name}')
            start = offset + 30
            end = start + n + e + packed
            if end > len(buf):
                break
            name = bytes(buf[start:start + n]).decode('utf8' if flags & 2048 else 'cp437')
            data = bytes(buf[start + n + e:end])
            offset = end
            if name.endswith('/'):
                continue
            if method == 8:
                data = zlib.decompressobj(-15).decompress(data, size + 1)
            if len(data) != size or zlib.crc32(data) != crc:
                raise ValueError(f'Corrupt member {name}')
            yield name, data
        del buf[:offset]


def entries(path):
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            if info.file_size > MAX_SIZE:
                raise ValueError(f'Unexpected size for {info.filename}')
            yield info.filename, z.read(info)  # checks CRC


def decode(args):
    record, raw = args
    if not raw:
        record.update(error='Empty source file')
        return record
    if raw.startswith(b'id=MagickCache\n'):
        record.update(error='ImageMagick cache metadata without external pixel data')
        return record
    repaired = record.get('source_sha256') in REPAIR_EOI
    if repaired:
        raw += b'\xff\xd9'
    try:
        with Image.open(BytesIO(raw)) as im:
            original_size = im.size
            if im.format == 'JPEG' and im.width * im.height > 60 * MILLION:
                # Ask libjpeg to downsample during decoding, before allocating RGB.
                im.draft('RGB', (1400, 1400))
            if im.width * im.height > 60 * MILLION:
                raise ValueError('Image above 60 MP')
            orient = im.getexif().get(274, 1)
            derivative = (im.format not in ('JPEG', 'PNG', 'WEBP')
                          or orient != 1 or im.size != original_size or getattr(im, 'is_animated', False))
            original_format = im.format
            im.load()
            rgb = ImageOps.exif_transpose(im).convert('RGB')
            if derivative:
                with BytesIO() as tmp:
                    rgb.save(tmp, format='PNG', compress_level=2)
                    raw = tmp.getvalue()
                ext = 'png'
            else:
                ext = {'JPEG': 'jpg', 'PNG': 'png', 'WEBP': 'webp'}[im.format]
            digest = sha256(raw).hexdigest()
            path = DIR / 'images' / digest[:2] / f'{digest}.{ext}'
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists() or path.stat().st_size != len(raw):
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    tmp.write(raw)
                Path(tmp.name).replace(path)
            record.update(id='d' + digest[:24], sha256=digest, image_path=str(path),
                          width=rgb.width, height=rgb.height, phash=str(imagehash.phash(rgb)),
                          derivative=derivative or repaired, source_format=original_format, error=None)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        record.update(error=str(exc))
    return record


def extract(item, complete, workers, mapping):
    archive = ARCHIVES / item['title']
    checkpoint = DIR / 'cache' / (archive.name + '.parquet')
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    old = {}
    if checkpoint.exists():
        old = {r['source_sha256']: r for r in pq.read_table(checkpoint).to_pylist()
               if not r['error'] and Path(r['image_path']).is_file()}
    rows = []
    members = entries(archive) if complete else prefix(archive)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in batched(members, 64):
            todo = []
            for name, raw in batch:
                source_hash = sha256(raw).hexdigest()
                drive_id = mapping.get((name, len(raw))) if archive.name.startswith('memdex_') else None
                if mapping and archive.name.startswith('memdex_') and not drive_id:
                    raise ValueError(f'Unmatched Drive file {name}')
                url = f'https://drive.google.com/file/d/{drive_id}/view' if drive_id else item['url']
                record = dict(old.get(source_hash, {}))
                record.update(archive=archive.name, member=name, source_sha256=source_hash, size=len(raw),
                              repaired_eoi=source_hash in REPAIR_EOI,
                              source_url=url, language='ru' if '_ru' in archive.name else 'en')
                rows.append(record)
                if source_hash not in old:
                    todo.append((record, raw))
            list(pool.map(decode, todo))
            if todo and len(rows) % 1024 == 0:
                save(rows, checkpoint)
    if rows:
        save(rows, checkpoint)
    return rows


def thumbnail(row):
    with Image.open(row['image_path']) as im:
        return np.asarray(im.convert('RGB').resize((128, 128), Image.Resampling.LANCZOS), dtype=np.int16)


def same_picture(a, b):
    # A shared template alone is insufficient. Reject even local differences
    # such as replacing a few characters, or a noticeably different aspect.
    if abs((a['width'] / a['height']) / (b['width'] / b['height']) - 1) > 0.01:
        return False
    diff = np.abs(thumbnail(a) - thumbnail(b))
    return diff.mean() <= 2 and diff.max() <= 36


def deduplicate(rows):
    by_sha, buckets, kept = {}, defaultdict(list), []
    for row in rows:
        if row.get('error'):
            row.update(status='decode_error' if row['size'] else 'empty_source', canonical_id=None)
            continue
        key = row['sha256']
        if key in by_sha:
            row.update(status='sha256', canonical_id=by_sha[key])
            continue
        h = int(row['phash'], 16)
        # With <= 4 differing bits, at least one of five disjoint groups matches.
        keys = [(s, (h >> s) & 8191) for s in range(0, 64, 13)]
        candidates = sorted({i for k in keys for i in buckets[k]})
        for i in candidates:
            other = kept[i]
            if (h ^ int(other['phash'], 16)).bit_count() <= 4 and same_picture(row, other):
                row.update(status='phash', canonical_id=other['id'])
                break
        else:
            row.update(status='kept', canonical_id=row['id'])
            for k in keys:
                buckets[k].append(len(kept))
            kept.append(row)
        by_sha[key] = row['canonical_id']
    if len({r['id'] for r in kept}) != len(kept):
        raise ValueError('ID collision')
    return kept


def build(preview=False, workers=4, skip_invalid=False):
    mapping = source_map()
    rows, checks = [], []
    for item in FILES:
        path = ARCHIVES / item['title']
        complete = path.exists() and path.stat().st_size == item['size']
        if not complete and not preview:
            raise FileNotFoundError(f'Run src/download_drive.py first. Missing or incomplete {path}')
        chunk = extract(item, complete, workers, mapping)
        rows.extend(chunk)
        checks.append(dict(archive=item['title'], complete=complete, members=len(chunk)))
        print(item['title'], 'complete' if complete else 'preview', len(chunk), flush=True)
        if not complete:
            break
    if not rows:
        raise RuntimeError('No complete members yet')
    kept = deduplicate(rows)
    report = dict(archives=checks, source_records=len(rows), status=dict(Counter(r['status'] for r in rows)),
                  kept_by_language=dict(Counter(r['language'] for r in kept)),
                  direct_sources=sum('/view?' not in r['source_url'] for r in rows),
                  repaired_eoi=sum(r['repaired_eoi'] for r in rows),
                  derivatives=sum(bool(r.get('derivative')) for r in rows))
    name = 'partial' if preview else 'memes'
    save(rows, DIR / ('partial_sources.parquet' if preview else 'sources.parquet'))
    if not preview and not skip_invalid and report['status'].get('decode_error'):
        raise ValueError('Review decode errors in data/full/sources.parquet')
    fields = ['id', 'image_path', 'source_url', 'sha256', 'phash', 'language']
    save([{k: r[k] for k in fields} for r in kept], DIR / f'{name}.parquet')
    (DIR / f'{name}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true', help='Build a separate preview from a partial download')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--skip-invalid', action='store_true',
                        help='Keep corrupt files in sources.parquet only')
    args = parser.parse_args()
    build(args.preview, args.workers, args.skip_invalid)
