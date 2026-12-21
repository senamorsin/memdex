#!/usr/bin/env bash
# One local inference run, with bounded concurrency and resumable output.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
port=11449
parallel=18
model="${MEMDEX_JUDGE_MODEL:-qwen3-vl:4b-instruct-q4_K_M}"
log=data/quality_v1/judge-server.log
if curl --noproxy '*' -sf --max-time 1 "http://127.0.0.1:$port/health" >/dev/null; then exit 2; fi
bash experiments/vlm_server.sh "$model" 224 "$parallel" "$port" >"$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..120}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -20 "$log"; exit 1; fi
    if curl --noproxy '*' -sf --max-time 1 "http://127.0.0.1:$port/health" >/dev/null; then
        if grep -q 'no usable GPU found' "$log"; then exit 1; fi
        .venv/bin/python -m experiments.quality.judge --port "$port" --parallel "$parallel" --model "$model" "$@"
        exit 0
    fi
    sleep 1
done
exit 1
