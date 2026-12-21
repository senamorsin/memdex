#!/usr/bin/env bash
# Launch llama.cpp directly from an Ollama GGUF installation. No external API.
set -euo pipefail
name=${1:-qwen3-vl:4b-instruct-q4_K_M}
visual=${2:-352}
parallel=${3:-12}
port=${4:-11440}
slot_ctx=${MEMDEX_SLOT_CTX:-1280}
[[ "$slot_ctx" =~ ^[1-9][0-9]*$ ]]
gpu_layers=${MEMDEX_GPU_LAYERS:-99}
[[ "$gpu_layers" =~ ^[0-9]+$ ]]
root=${OLLAMA_MODELS:-$HOME/.ollama/models}
bin=${LLAMA_DIR:-"$(dirname "$(readlink -f "$(command -v ollama)")")/../lib/ollama"}
cuda=${LLAMA_CUDA_DIR:-$bin/cuda_v13}
export LD_LIBRARY_PATH="$bin:$cuda:${LD_LIBRARY_PATH:-}"
export GGML_BACKEND_PATH="$cuda/libggml-cuda.so"
manifest="$root/manifests/registry.ollama.ai/library/${name/:/\/}"
get_blob() {
    python3 -c 'import json,sys; print(next(x["digest"] for x in json.load(open(sys.argv[1]))["layers"] if x["mediaType"] == "application/vnd.ollama.image." + sys.argv[2]).replace(":","-"))' "$manifest" "$1"
}
if [[ "$name" == gemma4:e2b ]]; then
    model=models/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf
    projector=models/gemma-4-E2B-it-GGUF/mmproj-F16.gguf
elif [[ "$name" == lfm3-vl:2b ]]; then
    model=models/LFM3-VL-2B-GGUF/LFM3-VL-2B-QAD-Q4_0.gguf
    projector=models/LFM3-VL-2B-GGUF/mmproj-LFM3-VL-2B-Q8_0.gguf
elif [[ "$name" == qwen3.5:2b ]]; then
    model=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf
    projector=models/Qwen3.5-2B-GGUF/mmproj-F16.gguf
else
    model="$root/blobs/$(get_blob model)"
    projector="$root/blobs/$(get_blob projector)"
fi
exec "$bin/llama-server" -m "$model" --mmproj "$projector" \
    --host 127.0.0.1 --port "$port" --cors-origins localhost --no-ui --offline -c "$((parallel * slot_ctx))" -np "$parallel" \
    --image-min-tokens 64 --image-max-tokens "$visual" --cache-type-k q8_0 --cache-type-v q8_0 \
    --flash-attn on -b 1024 -ub 1024 --reasoning off -ngl "$gpu_layers"
