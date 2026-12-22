#!/bin/bash
# Keep the existing LaMa forward completely independent.
set -euo pipefail
export MEMDEX_FORWARD=flux
if [[ ${1:-} == --autostart ]]; then
    export MEMDEX_FORWARD_AUTOSTART=1
    shift
fi
if [[ ${1:-} == --fallback ]]; then
    export MEMDEX_FORWARD=flux-fallback
    shift
fi
exec bash "$(dirname "$0")/lama_tunnel.sh" "$@"
