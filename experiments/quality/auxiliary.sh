#!/usr/bin/env bash
# Sequential encoders for 8 GiB cards.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for name in extra weak; do
    .venv/bin/python -m experiments.quality.encode "$name" mistral image
done
.venv/bin/python -m experiments.quality.extra_vision mem mistral crop
.venv/bin/python -m experiments.quality.encode weak nf4 ocr
.venv/bin/python -m experiments.quality.encode extra nf4 ocr
.venv/bin/python -m experiments.quality.extra_vision mem qv image joint
