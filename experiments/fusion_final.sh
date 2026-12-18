#!/bin/bash
# Score the fixed test fold only after the dev profile has been saved.
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
profile=experiments/fusion_frozen.json
test -s "$profile"
d=results/fusion5000/test
mkdir -p "$d"
for model in nf4 mistral; do
    .venv/bin/python -m experiments.fusion5000 prepare --split test --model "$model"
done
.venv/bin/python -m experiments.fusion5000 raw --split test
.venv/bin/python -m experiments.fusion5000 test-shortlist --split test
read -r depth batch < <(.venv/bin/python -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["depth"],p["batch_size"])' "$profile")
if (( depth )); then
  .venv/bin/python -u -m experiments.edge_pool --input "$d/shortlist.parquet" --output "$d/edge.parquet" --depth "$depth" --batch-size "$batch" --split test --frozen "$profile"
fi
.venv/bin/python -m experiments.fusion5000 finish --split test

