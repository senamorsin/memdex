#!/usr/bin/env bash
# Install only the production environment by default. Pass --all for validation.
set -euo pipefail
setup_environment() {
    local target="$1"
    local lock="$2"
    local -a options=()
    if [[ "$lock" != paddle5 ]]; then
        options=(--index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match)
    fi
    if [[ ! -x "$target/bin/python" ]]; then
        uv venv --python 3.12 "$target"
    fi
    uv pip install --python "$target/bin/python" "${options[@]}" -r "experiments/ocr/$lock.lock"
    # PaddleX also requires opencv-contrib. Both wheels own cv2, so make the runtime deterministic.
    uv pip install --python "$target/bin/python" --reinstall --no-deps opencv-python-headless==5.1.0.95
}
setup_environment .ocr-v5 paddle5
.ocr-v5/bin/python experiments/ocr/download.py eslav_PP-OCRv5_mobile_rec PP-OCRv5_mobile_det
if [[ "${1:-}" == --all ]]; then
    setup_environment .ocr-env paddle6
    setup_environment .ocr-easy easy
    .ocr-v5/bin/python experiments/ocr/download.py
    .ocr-easy/bin/python -c 'from easyocr import Reader; Reader(["ru", "en"], gpu=False)'
fi
