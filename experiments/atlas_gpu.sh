#!/bin/bash
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
while systemctl --user is-active --quiet memdex-atlas-cpu; do sleep 3; done
# Free the GPU while keeping the main site available using the same index on CPU.
if systemctl --user is-active --quiet memdex-web; then
    [[ "$(systemctl --user show memdex-web --value -p WorkingDirectory)" == "$PWD" ]]
    read -r scope device < <(curl --noproxy '*' -fs http://127.0.0.1:8731/api/info | .venv/bin/python -c 'import json,sys;d=json.load(sys.stdin);print(d["scope"],d["device"])')
    if [[ "$device" == cuda ]]; then
        trap 'bash experiments/local.sh "$scope"' EXIT
        bash experiments/local.sh "$scope" cpu-all
    fi
fi
status=0
for name in mini kasya16 giga mistral qv bge nf4; do
    date -Ins
    .venv/bin/python -u -m experiments.atlas_http "$name" || status=1
done
date -Ins
exit "$status"
