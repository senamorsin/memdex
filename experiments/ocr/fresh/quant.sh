#!/usr/bin/env bash
# Run after setup.sh and run.sh. Needs images from the full corpus for fixed calibration.
set -euo pipefail
export UV_CONCURRENT_DOWNLOADS=1
uv pip install --python .ocr-fresh/bin/python --target .ocr-quant --no-deps onnx==1.23.2 ml-dtypes==0.7.0
PYTHONPATH=.ocr-quant .ocr-fresh/bin/python -m experiments.ocr.fresh.quantize
for model in cyr_small_dynamic cyr_small_int8; do
    taskset -c 2,3 .ocr-fresh/bin/python src/ocr.py --model "$model" --limit 512 --dev-only --output results/ocr/fresh/pilot
done
taskset -c 2,3 .ocr-fresh/bin/python -m experiments.ocr.fresh.latency
taskset -c 2,3 .ocr-fresh/bin/python -m experiments.ocr.fresh.latency --medium
.ocr-fresh/bin/python -m experiments.ocr.fresh.paired_time
for model in cyr_small_dynamic cyr_small_int8; do
    .ocr-fresh/bin/python src/ocr.py --model "$model" --limit 512
done
.ocr-fresh/bin/python src/ocr_metrics.py --split dev
.ocr-fresh/bin/python experiments/ocr/boxes.py --split dev
.ocr-fresh/bin/python -m experiments.ocr.fresh.compare
