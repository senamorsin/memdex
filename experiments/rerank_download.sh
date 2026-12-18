#!/usr/bin/env bash
set -euo pipefail
dest=models/ru-reranker-edge-150m
url=https://huggingface.co/sshalimov04/ru-reranker-edge-150m/resolve/aa7d003322b1372533e754d6e24ee85daafffa4f
mkdir -p "$dest/onnx"
for file in config.json tokenizer_config.json tokenizer.json onnx/model_quantized.onnx; do
    if ! test -s "$dest/$file"; then
        # A fresh curl reads the current partial size on every attempt. Internal
        # --retry would truncate to the initial offset after an interrupted stream.
        for attempt in {1..60}; do
            date
            if curl -fsSL --connect-timeout 60 --speed-time 90 --speed-limit 2048 -C - "$url/$file" -o "$dest/$file.part"; then
                mv "$dest/$file.part" "$dest/$file"
                break
            fi
            stat -c '%n %s' "$dest/$file.part" || true
            sleep 5
        done
        test -s "$dest/$file"
    fi
done
echo "6e61871cb47540a5636daf1afc85bba310d2e3d88991bd0bb35a92b8e7df61b4  $dest/onnx/model_quantized.onnx" | sha256sum --check
