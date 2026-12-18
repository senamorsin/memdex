"""Estimate paired latency changes without treating repeated images as independent."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from src.ocr_metrics import write_csv

OUT = Path('results/ocr/fresh')
BASE = 'v5_mobile_cyr_small_original_512_cpu'


def compare(path):
    timings = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(path.open()):
        timings[row['variant']][row['id']].append(float(row['wall_ms']))
    ids = sorted(timings[BASE])
    assert len(ids) == 60
    indexes = np.random.default_rng(20261217).integers(len(ids), size=(10000, len(ids)))
    by_id = {}
    for variant, stats in timings.items():
        assert sorted(stats) == ids and all(len(r) == len(timings) for r in stats.values())
        by_id[variant] = np.asarray([np.mean(stats[mid]) for mid in ids])
    for name in sorted(set(by_id) - {BASE}):
        diff = by_id[name] - by_id[BASE]
        samples = diff[indexes].mean(axis=1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        yield dict(series=path.stem, variant=name, baseline=BASE, mean_diff_ms=diff.mean(), ci025=lo,
                   ci975=hi, ratio_of_means=by_id[name].mean()/by_id[BASE].mean(),
                   faster_images=int(np.sum(diff < 0)))


if __name__ == '__main__':
    rows = []
    for path in sorted(OUT.glob('latency*_rows_dev.csv')):
        rows.extend(compare(path))
    write_csv(OUT / 'latency_deltas_dev.csv', rows)
