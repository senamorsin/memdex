#!/bin/bash
# Private stand. Set MEMDEX_STAND_MODEL=mistral for a small Turing GPU. Pass its nvidia-smi index and the manifest hash.
set -eu
umask 077
cd "$(dirname "$0")/.."
[[ "${1:-}" =~ ^[0-9]+$ && "${2:-}" =~ ^[0-9a-f]{64}$ ]]
read -r gpu free cap busy <<< "$(nvidia-smi --id="$1" --query-gpu=uuid,memory.free,compute_cap,utilization.gpu --format=csv,noheader,nounits | tr -d ,)"
if [[ "${MEMDEX_STAND_MODEL:-nf4}" == mistral ]]; then
    if (( free < 4000 || ${cap%.*} < 7 || busy > 25 )); then
        echo "Expected an idle GPU with 4000 MiB free" >&2
        exit 1
    fi
elif (( free < 9000 || ${cap%.*} < 8 || busy > 25 )); then
    echo "Expected an idle Ampere or newer GPU with 9000 MiB free" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu" MEMDEX_MANIFEST="$2"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
exec .venv/bin/python -u -m experiments.stand
