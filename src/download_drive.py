"""Resumable download for the public archive files in experiments/drive.json."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

ROOT = Path('data/full/archives')
MANIFEST = Path('experiments/drive.json')
CHUNK = 32 * 1024**2


def download_chunk(spec):
    item, start = spec
    dest = ROOT / (item['title'] + '.parts') / f'{start:012d}'
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = item['size']
    end = min(start + CHUNK, total) - 1
    if dest.exists() and dest.stat().st_size == end - start + 1:
        return
    url = f'https://drive.usercontent.google.com/download?id={item["id"]}&export=download&confirm=t'
    tmp = dest.with_suffix('.tmp')
    part = dest.with_suffix('.partial')
    expected = end - start + 1
    for attempt in range(24):
        prefix = part.stat().st_size if part.exists() else 0
        if prefix == expected:
            part.replace(dest)
            print(item['title'], start, 'done', flush=True)
            return
        offset = start + prefix
        result = subprocess.run([
            'curl', '--fail', '--location', '--silent', '--show-error', '--connect-timeout', '20',
            '--max-time', '600', '--speed-limit', '4096', '--speed-time', '60', '--range',
            f'{offset}-{end}', '--output', str(tmp), '--write-out', '%header{content-range}', url,
        ], capture_output=True, text=True)
        if (result.stdout.strip() == f'bytes {offset}-{end}/{total}' and tmp.exists()
                and 0 < tmp.stat().st_size <= end - offset + 1):
            with part.open('ab') as out, tmp.open('rb') as src:
                shutil.copyfileobj(src, out)
            tmp.unlink()
            if part.stat().st_size == expected:
                part.replace(dest)
                print(item['title'], start, 'done', flush=True)
                return
        print(item['title'], start, 'retrying', result.returncode, result.stdout, result.stderr[:100], flush=True)
        time.sleep(min(2**attempt, 60))
    raise RuntimeError(f'Could not download range {start}-{end} of {item["title"]}')


def download(jobs):
    ROOT.mkdir(parents=True, exist_ok=True)
    files = json.loads(MANIFEST.read_text())
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for item in files:
            dest = ROOT / item['title']
            if dest.exists() and dest.stat().st_size == item['size'] and zipfile.is_zipfile(dest):
                continue
            starts = range(0, item['size'], CHUNK)
            list(pool.map(download_chunk, ((item, start) for start in starts)))
            tmp = dest.with_suffix('.assembling')
            chunks = [ROOT / (item['title'] + '.parts') / f'{start:012d}' for start in starts]
            with tmp.open('wb') as out:
                for part in chunks:
                    out.write(part.read_bytes())
            if tmp.stat().st_size != item['size'] or not zipfile.is_zipfile(tmp):
                raise ValueError(f'Failed size or ZIP directory check for {item["title"]}')
            tmp.replace(dest)
            for part in chunks:
                part.unlink()
            if not any(chunks[0].parent.iterdir()):
                chunks[0].parent.rmdir()
            print(dest, 'assembled', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', default=6, type=int)
    download(parser.parse_args().jobs)
