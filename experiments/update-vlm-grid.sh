#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
while ! .venv/bin/python - <<'PY'
import json
from pathlib import Path
for name in ['qwen35_2b_balanced','lfm3_2b_balanced']:
    for suffix in ('','_cyr_small'):
        path=Path(f'results/vlm/{name}{suffix}.stats.json')
        if not path.exists() or json.loads(path.read_text())['n']!=100:raise SystemExit(1)
PY
do sleep 45;done
exec 9>artifacts/evaluate.lock
flock 9
experiments/dev-refresh.sh kasya16 mini bge arctic e5 kasya bge8 bgecpu
.venv/bin/python -m src.report
