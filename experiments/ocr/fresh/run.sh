#!/usr/bin/env bash
# Run in the project root after setup and fetch. Writes 100 OCR outputs per
# configuration for indexing. Score only the dev split.
set -euo pipefail
sizes=("$@")
if [[ ${#sizes[@]} -eq 0 ]]; then
    sizes=(tiny small medium)
fi
.ocr-fresh/bin/python src/ocr.py --model v5_mobile --limit 512
.ocr-fresh6/bin/python src/ocr.py --model v6_small --limit 512
for size in "${sizes[@]}"; do
    .ocr-fresh/bin/python src/ocr.py --model "cyr_$size" --detector v5_mobile --limit 512
    .ocr-fresh6/bin/python src/ocr.py --model "cyr_$size" --detector v6_small --limit 512
done
.ocr-fresh/bin/python src/ocr_metrics.py --split dev
.ocr-fresh/bin/python experiments/ocr/boxes.py --split dev
.ocr-fresh/bin/python -m experiments.ocr.fresh.compare
