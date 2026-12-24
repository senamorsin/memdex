#!/bin/bash
# Restart only the local Memdex service for this workspace and check the new scope.
set -euo pipefail
scope="${1:-validation}"
[[ "$scope" == validation || "$scope" == full ]]
device="${2:-gpu}"
env_args=()
case "$device" in
  gpu) ;;
  cpu) env_args+=(--setenv=CUDA_VISIBLE_DEVICES=) ;;
  cpu-all) env_args+=(--setenv=CUDA_VISIBLE_DEVICES= --setenv=MEMDEX_CPU_ALL=1) ;;
  *) exit 2 ;;
esac
lan_interface=""
case "${3:-local}" in
  local) ;;
  lan) lan_interface=$(.venv/bin/python -m experiments.lan --address) ;;
  *) exit 2 ;;
esac
env_args+=(--setenv=MEMDEX_LAN="$lan_interface")
if [[ -n "${MEMDEX_FUSION_RERANKER:-}" ]]; then
    case "$MEMDEX_FUSION_RERANKER" in
      auto|edge|chopper) env_args+=(--setenv=MEMDEX_FUSION_RERANKER="$MEMDEX_FUSION_RERANKER") ;;
      *) echo 'Expected MEMDEX_FUSION_RERANKER=auto, edge or chopper' >&2; exit 2 ;;
    esac
fi
if [[ -n "${MEMDEX_ACCOUNTS_DB:-}" ]]; then
    env_args+=(--setenv=MEMDEX_ACCOUNTS_DB="$MEMDEX_ACCOUNTS_DB")
fi
for key in MEMDEX_FLUX_SOCKET MEMDEX_FLUX_FALLBACK_SOCKET MEMDEX_FLUX_TRANSLATE MEMDEX_EDITOR MEMDEX_LAMA_SOCKET MEMDEX_LAMA MEMDEX_FONT MEMDEX_LAMA_DEVICE MEMDEX_LAMA_THREADS MEMDEX_LAMA_WORKERS MEMDEX_LAMA_GPUS VPYSANO_HOME VPYSANO_PYTHON VPYSANO_LORA KLEIN_9B_BASE_MODEL_PATH; do
    if [[ -n "${!key:-}" ]]; then env_args+=(--setenv="$key=${!key}"); fi
done
test -s "artifacts/indexes/$scope/meta.json"
if systemctl --user is-active --quiet memdex-web; then
    [[ "$(systemctl --user show memdex-web --value -p WorkingDirectory)" == "$PWD" ]]
    systemctl --user stop memdex-web
fi
systemd-run --user --collect --unit memdex-web --property=Restart=always --property=RestartSec=5s --working-directory="$PWD" "${env_args[@]}" "$PWD"/experiments/serve.sh "$scope"
for i in {1..95};do
  if curl --max-time 2 --noproxy '*' -fs "http://127.0.0.1:8731/api/info" >results/web-info.tmp;then
    .venv/bin/python - "$scope" "$device" <<'PY'
import json,sys
data=json.load(open("results/web-info.tmp"))
assert data["scope"]==sys.argv[1]
assert len(data["examples"])==8
if sys.argv[2]!="cpu":
    assert data["mistral"] and (data["rerank"] or data["fusion_reranker"] == "chopper")
    assert data["vision"] == (sys.argv[1]=="validation")
print({k:v for k,v in data.items() if k!="examples"})
PY
    if [[ -n "$lan_interface" ]]; then
      url="http://${lan_interface%/*}:8731/"
      curl --max-time 5 --noproxy '*' -fsS "$url" >/dev/null
      echo "$url"
      .venv/bin/python experiments/lan_qr.py "$url"
    fi
    exit 0
  fi
  if ! systemctl --user is-active --quiet memdex-web; then break; fi
  sleep 1
done
journalctl --user -u memdex-web -n 25 --no-pager
exit 1
