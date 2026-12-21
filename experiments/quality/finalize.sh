#!/usr/bin/env bash
# Continue the local four-source build after the screening worker. Run at project root.
set -euo pipefail
umask 077
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
[[ ! -e data/final/current ]]
[[ "$(systemctl --user show memdex-final-vlm --value -p WorkingDirectory)" == "$PWD" ]]
while systemctl --user is-active --quiet memdex-final-screen; do
    sleep 10
done
# This is normally a cache check. If a batch was interrupted, finish pending rows.
.venv/bin/python -u -m experiments.quality.final_screen
bash experiments/quality/python.sh -u -m experiments.quality.final_build prepare
systemctl --user stop memdex-final-vlm
.venv/bin/python -u -m experiments.quality.final_vectors all --folder data/final/current.next
bash experiments/quality/python.sh -u -m experiments.quality.final_build publish
bash experiments/local.sh full gpu lan | cut -c1-105
.venv/bin/python -u -m experiments.quality.final_verify
