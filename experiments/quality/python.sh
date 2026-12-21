#!/usr/bin/env bash
# Run from the repository root. Keep the optional modelling packages separate.
set -euo pipefail
export PYTHONPATH=".venv/quality-libs${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
exec .venv/bin/python "$@"
