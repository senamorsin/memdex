#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
while [[ ! -s models/Qwen3-VL-Embedding-2B/model.safetensors ]] || systemctl --user is-active --quiet memdex-qv; do sleep 25;done
exec 9>artifacts/evaluate.lock
flock 9
.venv/bin/python -m src.vision dev
experiments/dev-refresh.sh qv
