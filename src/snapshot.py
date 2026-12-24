"""Use one immutable catalogue version for every index in a running process."""
import os
from pathlib import Path

pointer = Path('run/active-snapshot.txt')
name = os.getenv('MEMDEX_SNAPSHOT') or (pointer.read_text(encoding='ascii').strip() if pointer.exists() else 'final')
if not name.replace('-', '').isalnum():
    raise ValueError('Invalid snapshot name')
MEDIA = Path('run/final')
CATALOG = Path('run') / name
MODELS = Path('run/search')
SEARCH = MODELS if name == 'final' else CATALOG / 'search'
