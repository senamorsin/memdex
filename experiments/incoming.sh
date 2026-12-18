#!/bin/bash
set -euo pipefail
while [[ ! -s "$2" ]];do sleep 20;done
# Sequential launches with other newly downloaded text encoders.
exec 9>artifacts/evaluate.lock
flock 9
experiments/dev-refresh.sh "$1"
