"""Incrementally OCR the current Drive snapshot until a final manifest arrives.

Single writer. Each mini-run keeps checkpoints, writes a new temporary Parquet,
then atomically publishes a matching id snapshot. The final publication contains
exactly the rows and order of data/full/memes.parquet.
"""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/full'))
    parser.add_argument('--output', type=Path, default=Path('results/full'))
    parser.add_argument('--interval', type=int, default=45)
    parser.add_argument('--once', action='store_true', help='Process only the current snapshot')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--model', choices=['v5_mobile', 'cyr_tiny', 'cyr_small', 'cyr_medium',
                                            'cyr_small_dynamic', 'cyr_small_int8'],
                        default='v5_mobile', help='Entirely separate output directory per model')
    args = parser.parse_args()
    if args.model != 'v5_mobile' and args.output == Path('results/full'):
        args.output = args.output / args.model
    args.output.mkdir(exist_ok=True, parents=True)
    guard = (args.output / 'ocr.lock').open('w')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = None
    final = args.manifest / 'memes.parquet'
    while True:
        path = final if final.exists() else args.manifest / 'partial.parquet'
        if path.exists() and (path, path.stat().st_mtime_ns) != previous:
            previous = (path, path.stat().st_mtime_ns)
            start = time.monotonic()
            print(datetime.now().isoformat(), path, flush=True)
            subprocess.run([sys.executable, 'src/ocr.py', '--input', path, '--output', args.output,
                            '--model', args.model, '--limit', '512', '--device', 'cpu',
                            '--threads', str(args.threads), '--workers', str(args.workers),
                            '--checkpoint', '96', '--name', 'ocr'], check=True)
            table = pq.read_table(args.output / 'ocr.parquet', columns=['id', 'ocr_status'])
            stats = dict(manifest=str(path), modified_ns=previous[1], rows=len(table),
                         seconds=time.monotonic() - start, at=datetime.now().isoformat(),
                         **{state: table['ocr_status'].to_pylist().count(state)
                            for state in ['ok', 'error', 'no_text']})
            print(stats, flush=True)
            with (args.output / 'ocr_runs.jsonl').open('a') as log:
                log.write(json.dumps(stats) + '\n')
            if path == final:
                if pq.read_table(path, columns=['id'])['id'].to_pylist() != table['id'].to_pylist():
                    raise RuntimeError('The final manifest changed. Run again to reconcile.')
                if stats['error']:
                    raise RuntimeError('OCR errors remain. Inspect ocr_error and restart to retry.')
                return
            if args.once:
                return
            continue
        if args.once:
            raise FileNotFoundError(path)
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
