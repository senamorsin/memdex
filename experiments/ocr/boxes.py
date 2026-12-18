"""Build manual logical-block boxes and evaluate spatial OCR misses separately."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageOps
import pyarrow as pa
import pyarrow.parquet as pq
from shapely import Polygon, box, union_all


SOURCE = Path('experiments/ocr/boxes.txt')
REFERENCE = Path('data/ocr_ground_truth_boxes.parquet')
ROOT = Path('results/ocr')


def regions():
    manual = {}
    for line in SOURCE.read_text().splitlines():
        mid, _, encoded = line.partition(' ')
        assert mid not in manual
        manual[mid] = [tuple(map(int, coords.split())) for coords in encoded.split(',') if coords.strip()]
    return manual


def build():
    manual = regions()
    paths = {r['id']: r['image_path'] for r in pq.read_table('data/memes.parquet',
                                                             columns=['id', 'image_path']).to_pylist()}
    truth = {r['id']: (r['text'] or '').splitlines()
             for r in pq.read_table('data/ocr_ground_truth.parquet', columns=['id', 'text']).to_pylist()}
    assert set(paths) == set(truth) == set(manual) and len(paths) == 100
    records = []
    for mid in sorted(paths):
        with Image.open(paths[mid]) as image:
            width, height = ImageOps.exif_transpose(image).size
        blocks = []
        for i, (coords, text) in enumerate(zip(manual[mid], truth[mid], strict=True)):
            x1, y1, x2, y2 = coords
            assert 0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100 and text.strip(), mid
            bbox = [round(x1 * width / 100), round(y1 * height / 100),
                    round(x2 * width / 100), round(y2 * height / 100)]
            assert bbox[0] < bbox[2] and bbox[1] < bbox[3], mid
            blocks.append(dict(block_id=f'{mid}-{i}', text=text, bbox=bbox))
        records.append(dict(id=mid, width=width, height=height, blocks=blocks))
    pq.write_table(pa.Table.from_pylist(records), REFERENCE)
    print(len(records), 'images,', sum(len(r['blocks']) for r in records), 'manual boxes')


def spatial_scores(ref, pred):
    # Use the union to count overlapping predictions once. Any number of OCR lines
    # can cover a wrapped caption. The recognition string does not affect coverage.
    polygons = []
    for b in pred['ocr_blocks'] or []:
        polygon = Polygon(b['polygon'])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        polygons.append(polygon)
    coverage = union_all(polygons)
    for b in ref['blocks']:
        rect = box(*b['bbox'])
        ratio = coverage.intersection(rect).area / rect.area
        yield dict(id=ref['id'], block_id=b['block_id'], coverage=ratio,
                   missed=int(ratio < 0.1), under_quarter=int(ratio < 0.25), zero=int(ratio == 0))


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def score(split):
    ids = {r['target_meme_id'] for r in pq.read_table('data/queries.parquet', columns=['target_meme_id'],
                                                      filters=[('split', '=', split)]).to_pylist()}
    def read(path):
        result = {r['id']: r for r in pq.read_table(path, filters=[('id', 'in', sorted(ids))]).to_pylist()}
        assert ids == set(result)
        return result

    truth = read(REFERENCE)
    summary = []
    details = ROOT / 'spatial' / split
    details.mkdir(parents=True, exist_ok=True)
    for path in sorted(ROOT.glob('*.parquet')):
        pred = read(path)
        scores = [block for mid in sorted(ids) for block in spatial_scores(truth[mid], pred[mid])]
        write(details / f'{path.stem}.csv', scores)
        n = len(scores)
        missed = sum(r['missed'] for r in scores)
        summary.append(dict(variant=path.stem, split=split, images=len(ids), blocks=n, missed=missed,
                            missed_rate=missed / n, zero=sum(r['zero'] for r in scores),
                            under_quarter=sum(r['under_quarter'] for r in scores),
                            mean_coverage=sum(r['coverage'] for r in scores) / n))
        print(path.stem, missed, '/', n, 'missed')
    write(ROOT / f'boxes_{split}.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--split', choices=['dev', 'test'])
    args = parser.parse_args()
    if args.build:
        build()
    if args.split:
        score(args.split)
