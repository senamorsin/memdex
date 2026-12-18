"""Reproduce the numeric, dated evidence from pinned HF files, in one stream."""
import argparse
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).parent
OUTPUT = HERE / 'evidence.json'
SOURCES = HERE / 'sources.json'


def clean(value):
    return ' '.join(html.unescape(re.sub('<[^>]*>', ' ', value)).split())


def ru_rows(raw):
    rows = []
    for line in raw.splitlines():
        if not line.strip().startswith('<tr><td>'):
            continue
        cells = [clean(c) for c in re.findall(r'<td[^>]*>(.*?)</td>', line)]
        if len(cells) != 5:
            continue
        label = cells[0].replace(' ( For RapidOCR )', '')
        model, _, detector = label.partition(' DET: ')
        ned, ser, wer, accuracy = [float(x.rstrip('%')) for x in cells[1:]]
        rows.append(dict(model=model, detector=detector or None, one_minus_ned=ned,
                         ser_pct=ser, wer_pct=wer, accuracy_pct=accuracy))
    half = len(rows) // 2
    return dict(pages=rows[:half], crops=rows[half:])


def categories(raw):
    results = {}
    for chunk in raw.split('### ')[1:]:
        label = chunk.splitlines()[0]
        if 'pages' not in label:
            continue
        results[label] = []
        for line in chunk.splitlines():
            if not line.startswith('| ') or line.startswith(('| :', '| Model')):
                continue
            fields = [s.strip().rstrip('%') for s in line.strip('|').split('|')]
            model = re.sub(r'\[\*\*(.*?)\*\*\]\(.*?\)', r'\1', fields[0])
            results[label].append(dict(model=model, one_minus_ned=float(fields[1]),
                                       ser_pct=float(fields[2]), wer_pct=float(fields[3]),
                                       accuracy_pct=float(fields[4])))
    return results


def baked(raw):
    return {k.lower(): json.loads(re.search('const ' + k + r'=(.*);', raw)[1]) for k in ['PROV', 'DATA']}


def omni(raw):
    results = []
    for row in re.findall(r'<tr>(.*?)</tr>', raw.split('</table>')[0], flags=re.S):
        cells = [clean(c) for c in re.findall(r'<td[^>]*>(.*?)</td>', row, flags=re.S)]
        if len(cells) == 7:
            fields = ['overall', 'text_edit', 'formula_cdm', 'table_teds', 'table_teds_s', 'reading_order_edit']
            results.append(dict(model=cells[0], **dict(zip(fields, map(float, cells[1:]), strict=True))))
    assert len(results) == 5
    return results


def det(raw):
    rows = []
    for line in raw.splitlines():
        if not line.startswith('| '):
            continue
        cells = [s.strip().replace('**', '') for s in line.strip('|').split('|')]
        if cells[0] == 'Model' and 'Artistic' in cells:
            headers = cells[1:]
        if cells[0].startswith('PP-OCRv'):
            rows.append(dict(model=cells[0], **dict(zip(headers, map(float, cells[1:]), strict=True))))
    assert len(rows) == 5
    return rows


def english(raw):
    rows = list(csv.DictReader(io.StringIO(raw)))
    for row in rows:
        for key in list(row):
            if key not in ('Model', 'Open Source', 'Link'):
                try:
                    row[key] = float(row[key])
                except ValueError:
                    pass
    return rows


def read_files(root):
    root.mkdir(exist_ok=True, parents=True)
    raw = {}
    for k, item in json.loads(SOURCES.read_text()).items():
        path = root / item['cache']
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            data = subprocess.check_output(['curl', '--retry', '3', '-fsSL', item['raw']])
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError(f'Unexpected file at {item["raw"]}')
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Invalid snapshot {path}')
        raw[k] = path.read_text()
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/raw/ocr_benchmarks'))
    args = parser.parse_args()
    files = read_files(args.cache)
    scores = ru_rows(files['ru'])
    assert len(scores['pages']) == len(scores['crops']) == 7
    assert scores == ru_rows(files['ru_small_added'])
    prior = ru_rows(files['ru_earlier'])
    november = ru_rows(files['ru_november'])
    assert files['ru_november'] == files['ru_dec_preceding']
    assert all([x for x in scores[b] if 'Small Cyrillic' not in x['model']] == prior[b]
               for b in ('pages', 'crops'))
    for group in ('pages', 'crops'):
        after = {x['model']: x for x in prior[group]}
        changed = {x['model'] for x in november[group] if x != after[x['model']]}
        assert changed == {'PP-OCRv6 Medium Cyrillic', 'PP-OCRv6 Tiny Cyrillic'}
    old = baked(files['bhl_earlier'])
    bhl = baked(files['bhl'])
    before = {x['name']: x for x in old['data']}
    additions = [r['name'] for r in bhl['data'] if r['name'] not in before]
    same = [r['name'] for r in bhl['data'] if r == before.get(r['name'])]
    assert files['ocrbench_en'] == files['ocrbench_head']
    assert det(files['detector']) == det(files['detector_earlier'])
    out = dict(as_of='2026-12-17', sources=json.loads(SOURCES.read_text()),
               ru_hard=dict(dataset_revision='0b94b3042f616ccce008e6c64099795f6c8e8895',
                            n_pages=145, n_documents=29, n_crops=3182, **scores,
                            categories=categories(files['ru']), results_before_small=prior,
                            results_november=november,
                            data_files=json.loads((HERE / 'ru_dataset.json').read_text())),
               bhl=dict(**bhl, previous_version=old['prov'], new_labels=additions, same_rows=same),
               omni_v1_6=dict(n_pages=1651, measured='2026-11-20',
                             scope='Wentong self-report, selected baselines', rows=omni(files['omni'])),
               paddle_detector_hmean_pct=det(files['detector']),
               ocrbench_v2_en=english(files['ocrbench_en']))
    OUTPUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(f'{OUTPUT} {len(scores["pages"])} RU systems, {len(bhl["data"])} BHL models')


if __name__ == '__main__':
    main()
