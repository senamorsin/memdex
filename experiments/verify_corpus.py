"""Integrity checks and exact/possible overlap with the separate validation set."""
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import zipfile

import pyarrow.parquet as pq

ROOT = Path('data/full')


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def verify():
    sources = pq.read_table(ROOT / 'sources.parquet').to_pylist()
    catalog = pq.read_table(ROOT / 'memes.parquet').to_pylist()
    index = {x['id']: x for x in catalog}
    assert len(catalog) == len(index) == len({x['sha256'] for x in catalog})
    inventory = Counter()
    archive_hashes = []
    for item in json.loads(Path('experiments/drive.json').read_text()):
        path = ROOT / 'archives' / item['title']
        assert path.stat().st_size == item['size']
        archive_hashes.append(f'{digest(path)}  {path}\n')
        with zipfile.ZipFile(path) as archive:
            inventory.update((item['title'], info.filename, info.file_size)
                             for info in archive.infolist() if not info.is_dir())
    assert inventory == Counter((x['archive'], x['member'], x['size']) for x in sources)
    assert {x['id'] for x in sources if x['status'] == 'kept'} == set(index)
    for row in sources:
        if row['status'] in {'empty_source', 'decode_error'}:
            assert row['error'] and row['canonical_id'] is None
            continue
        assert row['canonical_id'] in index
        if row['status'] == 'kept':
            assert row['id'] == row['canonical_id']
            assert row['sha256'] == digest(Path(row['image_path']))
            assert row['source_url'].startswith('https://drive.google.com/')
    (ROOT / 'archives.sha256').write_text(''.join(archive_hashes))
    val = pq.read_table('data/memes.parquet', columns=['id','sha256','phash']).to_pylist()
    candidates = []
    exact = 0
    for v in val:
        ref = int(v['phash'], 16)
        for image in catalog:
            distance = (ref ^ int(image['phash'], 16)).bit_count()
            same = v['sha256'] == image['sha256']
            if same or distance <= 6:
                candidates.append([v['id'], image['id'], distance, same])
                exact += int(same)
    with (ROOT / 'validation_overlap.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['validation_id','drive_id','phash_distance','same_sha256'])
        writer.writerows(candidates)
    print(f'{len(sources)} sources, {len(index)} unique images, {len(candidates)} validation candidates, {exact} identical hashes.')


if __name__ == '__main__':
    verify()
