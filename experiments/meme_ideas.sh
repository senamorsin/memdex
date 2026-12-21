#!/usr/bin/env bash
# Offline text-only Qwen. Leave the local GPU available for search.
set -euo pipefail
cd "$(dirname "$0")/.."
bin=${LLAMA_DIR:-"$(dirname "$(readlink -f "$(command -v ollama)")")/../lib/ollama"}
model=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf
test -x "$bin/llama-server" && test -r "$model" || {
    echo 'Set LLAMA_DIR and download Qwen3.5-2B-Q4_K_M.gguf.' >&2
    exit 1
}
export LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES=""
exec "$bin/llama-server" -m "$model" --alias memdex-ideas \
    --host 127.0.0.1 --port 11471 --offline --cors-origins localhost \
    --no-ui --no-slots --log-disable --reasoning off -ngl 0 \
    -t 4 -tb 4 -np 2 -c 4096 --cache-ram 128 --threads-http 4
