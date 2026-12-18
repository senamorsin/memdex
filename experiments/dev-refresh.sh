#!/bin/bash
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for m in "$@"; do
 experiments/run.sh "$m" >"results/$m-dev.log" 2>&1
done
.venv/bin/python -m src.compare
