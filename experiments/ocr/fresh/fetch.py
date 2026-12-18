"""One stream, immutable HF revisions, verify Git blob IDs or SHA-256."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

CONFIG = json.loads(Path(__file__).with_name('weights.json').read_text())


def folder(size):
    return Path('models') / CONFIG[size]['repo'].split('/')[-1]


def download(size):
    cfg = CONFIG[size]
    folder(size).mkdir(exist_ok=True, parents=True)
    for name in ['LICENSE', 'NOTICE']:
        origin = Path(__file__).with_name('licenses') / name
        data = origin.read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != cfg['legal_blobs'][name]:
            raise RuntimeError(f'Invalid attribution file {name}')
        shutil.copyfile(origin, folder(size) / name)
    for name in ['inference.yml', 'inference.onnx']:
        f = cfg['files'][name]
        dest = folder(size) / name
        url = f'https://huggingface.co/{cfg["repo"]}/resolve/{cfg["revision"]}/{name}'
        part = dest.with_suffix(dest.suffix + '.part')
        if not dest.exists():
            for _ in range(10):
                if part.exists() and part.stat().st_size == f['size']:
                    break
                result = subprocess.run(['curl', '-fsSL', '-C', '-', '--connect-timeout', '20',
                                         '--max-time', '300', '-o', part, url])
                if result.returncode == 0:
                    break
                time.sleep(2)
        source = dest if dest.exists() else part
        data = source.read_bytes()
        if len(data) != f['size']:
            raise RuntimeError(f'Length mismatch for {source}')
        if f['sha256']:
            ok = hashlib.sha256(data).hexdigest() == f['sha256']
        else:
            ok = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == f['blob']
        if not ok:
            raise RuntimeError(f'Hash mismatch for {source}')
        source.replace(dest)
        print(dest, 'verified', len(data), flush=True)


if __name__ == '__main__':
    for size in sys.argv[1:] or ('tiny', 'small', 'medium'):
        download(size)
