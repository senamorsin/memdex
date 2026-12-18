"""Write dev-only diagnostic tables for the Cyrillic backend comparison."""
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from src.ocr_metrics import aggregate, score_one, write_csv
from experiments.ocr.boxes import spatial_scores

ROOT = Path('results/ocr')
OUT = ROOT / 'fresh'
OUT.mkdir(exist_ok=True, parents=True)


def paired_intervals(rows, baseline, variant, against='v5_mobile_original_512_cpu'):
    """Image-level resampling, preserving empty-reference insertions in numerators."""
    assert [r['id'] for r in rows] == [r['id'] for r in baseline]
    samples = np.random.default_rng(20261217).integers(len(rows), size=(10000, len(rows)))
    for metric, edits, ref in [('cer', 'char_edits', 'ref_chars'), ('wer', 'word_edits', 'ref_words')]:
        total = np.array([r[ref] for r in baseline])
        diff = np.array([r[edits] - b[edits] for r, b in zip(rows, baseline, strict=True)])
        resampled = diff[samples].sum(axis=1) / total[samples].sum(axis=1)
        lo, hi = np.quantile(resampled, [0.025, 0.975])
        yield dict(variant=variant, baseline=against,
                   split='dev', metric=metric, delta=diff.sum() / total.sum(), ci025=lo, ci975=hi,
                   better=(diff < 0).sum(), equal=(diff == 0).sum(), worse=(diff > 0).sum())


def main():
    ids = {x['target_meme_id'] for x in pq.read_table('data/queries.parquet', columns=['target_meme_id'],
                                                     filters=[('split', '=', 'dev')]).to_pylist()}

    def dev(path, columns=None):
        d = {x['id']: x for x in pq.read_table(path, columns=columns,
                                               filters=[('id', 'in', sorted(ids))]).to_pylist()}
        assert ids == set(d)
        return d

    truth = dev('data/ocr_ground_truth.parquet')
    boxes = dev('data/ocr_ground_truth_boxes.parquet')
    langs = dev('data/memes.parquet', columns=['id', 'language'])
    files = [ROOT / f'{name}_original_512_cpu.parquet' for name in ['v5_mobile', 'v6_small']]
    files.extend(sorted(ROOT.glob('*_cyr_*.parquet')))
    summary = []
    deltas = []
    by_name = {}
    for path in files:
        assert pq.ParquetFile(path).metadata.num_rows == 100
        predictions = dev(path)
        scores = []
        for mid in sorted(ids):
            row = score_one(mid, truth[mid]['text'] or '', predictions[mid])
            spatial = list(spatial_scores(boxes[mid], predictions[mid]))
            row.update(spatial_misses=sum(b['missed'] for b in spatial), language=langs[mid]['language'])
            scores.append(row)
        write_csv(OUT / (path.stem + '_dev.csv'), scores)
        by_name[path.stem] = scores
        if path == files[0]:
            baseline = scores
        else:
            deltas.extend(paired_intervals(scores, baseline, path.stem))
        for group in ['all', 'ru', 'en']:
            subset = [r for r in scores if group == 'all' or r['language'] == group]
            stats = aggregate(subset)
            spatial = sum(r['spatial_misses'] for r in subset)
            summary.append(dict(variant=path.stem, split='dev', group=group, spatial_misses=spatial,
                                spatial_miss_rate=spatial / stats['blocks'], **stats))
            print(f"{path.stem:43s} {group:4s} CER={stats['cer']:.4f} WER={stats['wer']:.4f} "
                  f"missed={spatial}/{stats['blocks']} mean={stats['mean_ms']:.1f} ms")
    write_csv(OUT / 'dev.csv', summary)
    write_csv(OUT / 'paired_dev.csv', deltas)
    small = 'v5_mobile_cyr_small_original_512_cpu'
    if small in by_name:
        pairs = []
        for variant, stats in by_name.items():
            if variant != small:
                pairs.extend(paired_intervals(stats, by_name[small], variant, against=small))
        write_csv(OUT / 'paired_small_dev.csv', pairs)


if __name__ == '__main__':
    main()
