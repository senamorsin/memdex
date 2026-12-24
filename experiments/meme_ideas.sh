#!/usr/bin/env bash
# Offline text generation only. Leave the local GPU available for search.
set -euo pipefail
cd "$(dirname "$0")/.."
bin=${LLAMA_DIR:-"$(dirname "$(readlink -f "$(command -v ollama)")")/../lib/ollama"}
case "${1:-qwen}" in
    qwen)
        model=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf
        port=11471
        options=(-t 4 -tb 4 --cache-ram 128)
        ;;
    gemma)
        model=models/gemma-4-12B-it-qat-q4_0-gguf/gemma-4-12b-it-qat-q4_0.gguf
        port=11472
        options=(-t 6 -tb 7 --cache-ram 0 --load-mode none)
        ;;
    *) echo "Use qwen or gemma" >&2; exit 2 ;;
esac
test -x "$bin/llama-server" && test -r "$model" || {
    echo "Set LLAMA_DIR and download $model." >&2
    exit 1
}
host=127.0.0.1
if [[ -n "${MEMDEX_LLM_SOCKET_DIR:-}" ]]; then
    umask 077
    dir="$MEMDEX_LLM_SOCKET_DIR"
    if [[ "$dir" != /* || ! -d "$dir" || ! -O "$dir" || $(stat -Lc %a "$dir") != 700 ]]; then
        echo "Use an absolute, private socket directory you own (mode 0700)." >&2
        exit 1
    fi
    host="$dir/${1:-qwen}.sock"
fi
export LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES=""
exec "$bin/llama-server" -m "$model" --alias memdex-ideas \
    --host "$host" --port "$port" --offline --cors-origins localhost \
    --no-ui --no-slots --log-disable --reasoning off -ngl 0 \
    -np 2 -c 4096 --threads-http 4 "${options[@]}"
