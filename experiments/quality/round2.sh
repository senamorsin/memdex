#!/usr/bin/env bash
# Prepare the additional independent round without touching its votes.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python - <<'PY'
from experiments.quality.context import ROOT,SECOND,read,embed
import pyarrow.parquet as pq
import numpy as np
ids=[r['id'] for r in read(SECOND)['items'] if r['split']=='train']
target=ROOT/'round2'
target.mkdir(exist_ok=True)
for field in ('images','ocr'):
    t=pq.read_table(ROOT/'extra'/(field+'.parquet'), filters=[('id','in',ids)])
    assert len(t)==len(ids)
    pq.write_table(t,target/(field+'.parquet'))
np.savez(target/'mistral_image.npz',ids=ids,X=embed(ROOT/'extra','mistral_image',ids))
PY
bash experiments/quality/describe.sh round2
.venv/bin/python -m experiments.quality.encode round2 nf4 ocr desc meaning caption
.venv/bin/python -m experiments.quality.encode round2 bge ocr desc meaning
.venv/bin/python -m experiments.quality.extra_vision round2 mistral crop
.venv/bin/python -m experiments.quality.extra_vision round2 qv image joint
