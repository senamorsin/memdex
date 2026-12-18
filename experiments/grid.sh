#!/bin/bash
# Warm query timings and fresh document encode timings for every installed candidate.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
py=.venv/bin/python
for m in $("$py" -c 'import json;print(*json.load(open("experiments/encoders.json"))["models"])'); do
    date -Ins
    echo "$m"
    experiments/run.sh "$m" --measure > "results/$m-dev.log" 2>&1 || { tail -12 "results/$m-dev.log"; exit 1; }
done
"$py" -m src.vision dev --measure
"$py" -m src.vision dev --measure --mistral
"$py" -m src.compare
"$py" -m src.report
date -Ins
