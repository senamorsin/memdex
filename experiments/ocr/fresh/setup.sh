#!/usr/bin/env bash
# Production by default. --all also installs v6 detection and the other recognizers.
set -euo pipefail

setup_env() {
    local target="$1"
    shift
    if [[ ! -x "$target/bin/python" ]]; then
        uv venv --python 3.12 "$target"
    fi
    uv pip install --python "$target/bin/python" "$@"
    uv pip install --python "$target/bin/python" --reinstall --no-deps opencv-python-headless==5.1.0.95
}

setup_env .ocr-fresh -r experiments/ocr/fresh/requirements.txt
.ocr-fresh/bin/python experiments/ocr/download.py PP-OCRv5_mobile_det
.ocr-fresh/bin/python experiments/ocr/fresh/fetch.py small
if [[ "${1:-}" == --all ]]; then
    setup_env .ocr-fresh6 --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
        -r experiments/ocr/paddle6.lock onnxruntime==1.32.0
    .ocr-fresh/bin/python experiments/ocr/download.py PP-OCRv6_small_det eslav_PP-OCRv5_mobile_rec
    .ocr-fresh/bin/python experiments/ocr/fresh/fetch.py tiny medium
fi
