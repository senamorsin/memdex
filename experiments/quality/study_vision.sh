#!/usr/bin/env bash
# CPU-only, loopback-only scorer. Shut the temporary vision worker down on exit.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MEMDEX_SLOT_CTX=2048 MEMDEX_GPU_LAYERS=0 CUDA_VISIBLE_DEVICES=""
log_dir=$(.venv/bin/python -c 'from experiments.quality.generation_study import ROOT; print(ROOT)')
bash experiments/vlm_server.sh qwen3-vl:4b-instruct-q4_K_M 576 2 11446 > "$log_dir/vision.log" 2>&1 &
worker=$!
trap 'kill -TERM "$worker" 2>/dev/null || true' EXIT
for ((i=0;i<60;i++)); do
    kill -0 "$worker" || exit 1
    if curl --max-time 1 -fs http://127.0.0.1:11446/health >/dev/null; then
        .venv/bin/python -u -m experiments.quality.study_models --vision
        exit
    fi
    sleep 1
done
exit 1
