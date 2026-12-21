#!/usr/bin/env bash
# The same Qwen3-VL profile and projector as the full index.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
root=data/quality_v1/"${1:?name of image batch}"
port=11448
if curl --noproxy '*' -sf --max-time 1 "http://127.0.0.1:$port/health" >/dev/null; then exit 2; fi
bash experiments/vlm_server.sh qwen3-vl:4b-instruct-q4_K_M 160 20 "$port" > "$root/llama.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..120}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -20 "$root/llama.log"; exit 1; fi
    if curl --noproxy '*' -sf --max-time 1 "http://127.0.0.1:$port/health" >/dev/null; then
        if grep -q 'no usable GPU found' "$root/llama.log"; then exit 1; fi
        args=(src/vlm.py --port "$port" --parallel 20 --max-visual-tokens 160 --max-side 416
              --input "$root/images.parquet" --partial "$root/images.parquet" --out "$root"
              --balanced --ocr "$root/ocr.parquet" --ocr-profile cyr_small)
        .vlm-env/bin/python "${args[@]}"
        if ! .venv/bin/python -c 'import json,sys; s=json.load(open(sys.argv[1]));sys.exit(s["n"]!=s["ok"])' "$root/qwen3vl4_q4_balanced_cyr_small.stats.json"; then
            .vlm-env/bin/python "${args[@]}" --retry-errors
        fi
        exit 0
    fi
    sleep 1
done
exit 1
