"""Audit OCR manifests, new recognition model digests and dev-only scores."""
import csv
import json
from pathlib import Path
import pyarrow.parquet as pq

from src.ocr import CYRILLIC, file_hash

ROOT = Path('results/ocr')
HERE = Path(__file__).parent


def read(name):
    with name.open() as f:
        return list(csv.DictReader(f))


def main():
    variants = {p.stem for p in ROOT.glob('*.parquet')}
    expected = {f'{det}_cyr_{size}_original_512_cpu' for size in ['small', 'medium', 'tiny']
                for det in ['v5_mobile', 'v6_small']}
    expected.update(f'v5_mobile_cyr_small_{t}_original_512_cpu' for t in ['dynamic', 'int8'])
    assert expected <= variants
    ids = {x['target_meme_id'] for x in pq.read_table('data/queries.parquet', columns=['target_meme_id'],
                                                     filters=[('split', '=', 'dev')]).to_pylist()}
    assert len(ids) == 60
    for table in ('dev.csv', 'boxes_dev.csv'):
        rows = read(ROOT / table)
        assert len(rows) == len(variants) and {r['variant'] for r in rows} == variants
    for name in sorted(expected):
        path = ROOT / (name + '.parquet')
        cfg = json.loads(path.with_suffix('.json').read_text())
        assert pq.ParquetFile(path).metadata.num_rows == 100
        for model, checksum in cfg['models'].items():
            assert file_hash(Path('models', model)) == checksum
        dev = pq.read_table(path, filters=[('id', 'in', sorted(ids))]).to_pylist()
        assert {r['id'] for r in dev} == ids and len(dev) == 60
        assert all(r['ocr_status'] in ('no_text','ok') and r['ocr_variant'] == name for r in dev)
        assert all(bool(r['ocr_raw']) == bool(r['ocr_blocks']) == (r['ocr_status'] == 'ok') for r in dev)
        assert all(0 <= b['confidence'] <= 1.00001 for r in dev for b in r['ocr_blocks'])
        if 'dynamic' in name or 'int8' in name:
            folder = Path('models', CYRILLIC[cfg['model']])
            meta = json.loads((folder / 'conversion.json').read_text())
            assert meta['sha256'] == file_hash(folder / 'inference.onnx')
            if 'int8' in name:
                assert meta['calibration_sha256'] == file_hash(HERE / 'calibration.json')
            pilot = pq.read_table(ROOT / 'fresh' / 'pilot' / path.name).to_pylist()
            assert {r['id']:r['ocr_raw'] for r in dev} == {r['id']:r['ocr_raw'] for r in pilot}
    for path in (ROOT / 'fresh').glob('latency*_rows_dev.csv'):
        rows = read(path)
        assert {r['id'] for r in rows} == ids
        models = {r['variant'] for r in rows}
        assert len(rows) == len(ids) * len(models)**2
        for name in models:
            for mid in ids:
                positions = [int(x['position']) for x in rows if x['variant'] == name and x['id'] == mid]
                assert sorted(positions) == list(range(len(models)))
    print(len(variants), 'configuration rows across both metric files,', len(expected),
          'new model manifests verified, dev-only metrics.')


if __name__ == '__main__':
    main()
