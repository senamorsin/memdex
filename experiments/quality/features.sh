#!/usr/bin/env bash
# From the repository root, build anonymous inputs for the one-time development study.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
base=data/quality_v1/mem
if [[ -f results/quality_v1/frozen.json ]]; then
    echo "В этой копии уже зафиксирован тест. Для нового обучения нужна отдельная рабочая папка." >&2
    exit 1
fi
test -s data/quality_pilot/manifest.json
mkdir -p "$base" results/quality_v1
if [[ -e "$base/images.parquet" ]]; then
    cmp data/quality_pilot/for_review.parquet "$base/images.parquet"
else
    cp data/quality_pilot/for_review.parquet "$base/images.parquet"
fi
.ocr-fresh/bin/python src/ocr.py --model cyr_small --limit 512 --workers 2 --threads 2 \
    --name ocr --input "$base/images.parquet" --output "$base"
bash experiments/quality/describe.sh mem
.venv/bin/python -m experiments.quality.encode mem mistral image
.venv/bin/python -m experiments.quality.encode mem nf4 ocr desc meaning caption
.venv/bin/python -m experiments.quality.encode mem bge ocr desc meaning
.venv/bin/python -m experiments.quality.pool
bash experiments/quality/auxiliary.sh
