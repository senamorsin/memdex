#!/usr/bin/env bash
# Run from the repository root. Runs sequentially. Evaluates dev only.
set -euo pipefail
V5=.ocr-v5/bin/python
V6=.ocr-env/bin/python
EASY=.ocr-easy/bin/python
for size in 512 960; do
    for mode in original contrast upscale sharpen; do
        "$V5" src/ocr.py --model v5_mobile --mode "$mode" --limit "$size"
    done
    for model in v6_tiny v6_small; do
        "$V6" src/ocr.py --model "$model" --limit "$size"
    done
done
"$V5" src/ocr.py --model v5_mobile --limit 384 --threads 1
"$V5" src/ocr.py --model v5_mobile --limit 704
"$V5" src/ocr.py --model v5_server --limit 960
"$V6" src/ocr.py --model v6_medium --limit 512
"$EASY" src/ocr.py --model easy_int8 --limit 768
"$EASY" src/ocr.py --model easy --limit 768 --device gpu
"$V5" src/ocr_metrics.py --split dev
"$V5" -m experiments.ocr.dev_audit --timing

"$V5" experiments/ocr/boxes.py --build --split dev
