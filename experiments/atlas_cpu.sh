#!/bin/bash
set -eu
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
for name in bm25s bgecpu bge8 kasya arctic e5; do
  date -Ins
  .venv/bin/python -u -m experiments.atlas_http "$name"
done
date -Ins
