"""Select unrelated full-corpus crops once. No reference texts are read or saved."""
from collections import Counter
import json
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).parent
PLAN = ROOT / 'calibration.json'


def manifest():
    path = Path('data/full/memes.parquet')
    return path if path.exists() else path.with_name('partial.parquet')


def unrelated(rows):
    held_out = pq.read_table('data/memes.parquet', columns=['sha256', 'phash']).to_pylist()
    keys = {r['sha256'] for r in held_out}
    hashes = [int(r['phash'], 16) for r in held_out]
    for row in rows:
        digest = int(row['phash'], 16)
        if row['sha256'] not in keys and all((digest ^ h).bit_count() >= 15 for h in hashes):
            yield row


def main():
    if PLAN.exists():
        raise FileExistsError('The calibration crops have already been fixed.')
    source = pq.read_table(manifest(), columns=['id', 'language', 'sha256', 'phash']).to_pylist()
    blocks = pq.read_table('results/full/cyr_small/ocr.parquet', columns=['id', 'ocr_blocks'])
    boxes = {r['id']: [b['polygon'] for b in r['ocr_blocks'][:6]] for r in blocks.to_pylist() if r['ocr_blocks']}
    quota = Counter(ru=24, en=8)
    selected = []
    for row in unrelated(sorted(source, key=lambda x: x['sha256'])):
        lang = row['language']
        mid = row['id']
        # OpenCV reports a premature end of the JPEG data segment for this source.
        if mid == 'd00080878fc671473e3d8286c':
            continue
        if quota[lang] > 0 and mid in boxes:
            selected.append(dict(**row, polygons=boxes[mid]))
            quota[lang] -= 1
        if not quota.total():
            break
    assert len(selected) == 32
    print(len(selected), 'images,', sum(len(s['polygons']) for s in selected), 'crops')
    PLAN.write_text('[\n' + ',\n'.join(json.dumps(s, separators=(',', ':')) for s in selected) + '\n]\n')


if __name__ == '__main__':
    main()
