"""Balanced paired timing of FP32 and quantized recognizers on the same dev images."""
import argparse
import json
import os
from pathlib import Path
import time

from src import ocr
from src.ocr_metrics import write_csv
import numpy as np
import pyarrow.parquet as pq

OUT = Path('results/ocr/fresh')
PILOT = OUT / 'pilot'
BASE = 'v5_mobile_cyr_small_original_512_cpu'


def table(path, ids, columns):
    return {r['id']: r for r in pq.read_table(path, columns=['id', *columns],
                                              filters=[('id', 'in', sorted(ids))]).to_pylist()}


def load(name, root, ids):
    path = root / (name + '.parquet')
    cfg = json.loads(path.with_suffix('.json').read_text())
    assert cfg['limit'] == 512 and cfg['device'] == 'cpu' and cfg['batch'] == 8
    assert cfg['model'].startswith('cyr_') and cfg['threads'] == 2 and cfg['workers'] == 1
    assert cfg['detector'] == 'PP-OCRv5_mobile_det'
    for model, digest in cfg['models'].items():
        if ocr.file_hash(Path('models', model)) != digest:
            raise ValueError(f'Unexpected model {model}')
    ocr.init_engine(cfg)
    return ocr.ENGINE, table(path, ids, ['ocr_raw'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--medium', action='store_true', help='Compare Small to Medium instead of INT8')
    args = parser.parse_args()
    ids = {x['target_meme_id'] for x in pq.read_table('data/queries.parquet', columns=['target_meme_id'],
                                                     filters=[('split', '=', 'dev')]).to_pylist()}
    assert len(ids) == 60
    images = table('data/memes.parquet', ids, ['image_path'])
    engines = {BASE: load(BASE, OUT.parent, ids)}
    if args.medium:
        name = 'v5_mobile_cyr_medium_original_512_cpu'
        engines[name] = load(name, OUT.parent, ids)
    else:
        for suffix in ['dynamic', 'int8']:
            name = f'v5_mobile_cyr_small_{suffix}_original_512_cpu'
            engines[name] = load(name, PILOT, ids)
    names = list(engines)
    seed = 20261217
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in range(len(names)):
        for i, mid in enumerate(rng.permutation(sorted(ids))):
            start = (repeat + sorted(ids).index(mid)) % len(names)
            for position, name in enumerate(names[start:] + names[:start]):
                ocr.ENGINE, previous = engines[name]
                cpu = time.process_time_ns()
                row = ocr.infer((mid, images[mid]['image_path'], 'original', name))
                cpu_ms = (time.process_time_ns() - cpu) / 1e6
                if row['ocr_status'] == 'error' or row['ocr_raw'] != previous[mid]['ocr_raw']:
                    raise ValueError((name, mid, row['ocr_error'] or 'Different recognized text'))
                rows.append(dict(variant=name, id=mid, repeat=repeat, index=i, position=position,
                                 wall_ms=row['ocr_ms'], process_ms=cpu_ms))
        print(f'{repeat+1}/{len(names)}', flush=True)
    prefix = 'latency_medium' if args.medium else 'latency'
    write_csv(OUT / f'{prefix}_rows_dev.csv', rows)
    summary = []
    for name in names:
        subset = [r for r in rows if r['variant'] == name]
        wall = np.array([r['wall_ms'] for r in subset])
        cpu = np.array([r['process_ms'] for r in subset])
        summary.append(dict(variant=name, split='dev', n_images=len(ids), n_observations=len(wall),
                            seed=seed, cores=' '.join(map(str, sorted(os.sched_getaffinity(0)))),
                            mean_ms=wall.mean(), median_ms=np.median(wall), p95_ms=np.percentile(wall, 95),
                            cpu_mean_ms=cpu.mean(), cpu_median_ms=np.median(cpu)))
        print(name, np.round([wall.mean(), np.median(wall), np.percentile(wall, 95), cpu.mean()], 2))
    write_csv(OUT / f'{prefix}_dev.csv', summary)


if __name__ == '__main__':
    main()
