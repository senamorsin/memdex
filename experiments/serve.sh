#!/bin/bash
set -eu
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MEMDEX_SCOPE="${1:-validation}"
if [[ -n "${MEMDEX_LAN:-}" ]]; then
    exec .venv/bin/python -m experiments.lan
fi
exec .venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port "${PORT:-8731}" --no-access-log
