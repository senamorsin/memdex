#!/bin/bash
# Run in the existing offline FLUX 3 environment on the private GPU server.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=${MEMDEX_FLUX_HOME:?Specify the offline FLUX checkout}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Select one free GPU by UUID}
export MEMDEX_FLUX_MODEL="${MEMDEX_FLUX_MODEL:-$root/mirror}"
export MEMDEX_FLUX_SOCKET="${MEMDEX_FLUX_SOCKET:-$here/run/flux.sock}"
export PYTHONPATH="$root/diffusers/src" HF_HOME="$root/hf"
export OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
cd "$root"
exec "$root/.venv/bin/python" -u "$here/flux_worker.py"
