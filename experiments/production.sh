#!/bin/bash
# Single GPU pipeline based solely on the dev-frozen choice.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
py=.venv/bin/python
mkdir -p results/full
"$py" -m src.leaders >results/full/plan.tmp
mv results/full/plan.tmp results/full/plan.json
profile=$("$py" -c 'import json; print(json.load(open("experiments/frozen.json"))["production"]["vlm"])')
export VLM_VARIANT="${profile%_balanced*}"
case "$profile" in
    *_balanced_cyr_medium) export VLM_OCR_PROFILE=cyr_medium ;;
    *_balanced_cyr_small) export VLM_OCR_PROFILE=cyr_small ;;
    *_balanced) export VLM_OCR_PROFILE=default ;;
    *) echo "Unexpected production profile $profile"; exit 2 ;;
esac
date -Ins
bash experiments/run_vlm.sh full balanced --follow 120
if ! "$py" -c 'import sys,json; s=json.load(open(sys.argv[1]));sys.exit(s["n"]!=s["ok"])' "results/full/vlm/$profile.stats.json"; then
    bash experiments/run_vlm.sh full balanced --retry-errors
fi
date -Ins
"$py" -m src.index full
"$py" -m src.canonical full
"$py" -m src.audit full
"$py" -m src.vision full --mistral
date -Ins
