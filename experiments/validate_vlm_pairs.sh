#!/usr/bin/env bash
# Wait for the selected download to be verified, serialize with embedding experiments.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts results/vlm
variant=${1:?Use qwen35_2b, lfm3_2b or gemma4_e2b}
case "$variant" in
    qwen35_2b) checkpoint=models/Qwen3.5-2B-GGUF/mmproj-F16.gguf ;;
    lfm3_2b) checkpoint=models/LFM3-VL-2B-GGUF/mmproj-LFM3-VL-2B-Q8_0.gguf ;;
    gemma4_e2b) checkpoint=models/gemma-4-E2B-it-GGUF/mmproj-F16.gguf ;;
    *) echo "Unsupported variant $variant" >&2; exit 2 ;;
esac
while [[ ! -s "$checkpoint" ]]; do sleep 15; done
export VLM_VARIANT="$variant"
for profile in default cyr_small; do
    export VLM_OCR_PROFILE="$profile"
    echo "$(date -Is) $VLM_VARIANT / $profile"
    flock artifacts/evaluate.lock bash -ec '
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        if ((used > 1024)); then
            echo "GPU has $used MiB in use after acquiring lock, retry later." >&2
            exit 3
        fi
        exec bash experiments/run_vlm.sh validation balanced
    '
    cp results/vlm/llama-11440.log "results/vlm/${variant}_${profile}.log"
done
