"""Rebuild search only when the labelled catalogue changes."""
import hashlib
from pathlib import Path
import subprocess
import sys

def ensure():
    from src.snapshot import CATALOG, SEARCH as root
    root.mkdir(exist_ok=True,parents=True)
    version=hashlib.sha256((CATALOG/'index.json').read_bytes()).hexdigest()[:16]
    for name,module,files in [('giga','experiments.build_search',['giga.npy','desc.json','ocr.json']),
                              ('passages','src.search_encoder',['passages.npy'])]:
        stamp=root/(name+'.version')
        if not stamp.exists() or stamp.read_text()!=version or not all((root/f).is_file() for f in files):
            subprocess.run([sys.executable,'-X','utf8','-m',module],check=True)
if __name__=='__main__':ensure()
