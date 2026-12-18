#!/bin/bash
# First verify the frozen profiles and the exact dev artifacts.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
py=.venv/bin/python
exec 8>artifacts/final.lock
flock -n 8
"$py" -m experiments.seal --run
"$py" -m src.compare --final
.ocr-v5/bin/python src/ocr_metrics.py --split test
.ocr-v5/bin/python experiments/ocr/boxes.py --split test
"$py" -m src.analysis
"$py" -m src.uncertainty
"$py" -m src.index validation
"$py" -m src.canonical validation
"$py" -m src.audit validation
"$py" -m src.vision validation
"$py" -m src.vision validation --mistral
