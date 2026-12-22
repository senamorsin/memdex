#!/bin/bash
set -eu
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MEMDEX_SCOPE="${1:-validation}"
# Only attach forwards explicitly installed for this checkout. The sockets
# may not exist yet while SSH is reconnecting after login.
if [[ "$MEMDEX_SCOPE" == full && -n ${XDG_RUNTIME_DIR:-} && ! -v MEMDEX_FLUX_SOCKET ]]; then
    enabled_forward() {
        local unit=$1
        systemctl --user is-enabled --quiet "$unit.service" 2>/dev/null &&
            [[ $(systemctl --user show "$unit.service" -p WorkingDirectory --value) == "$PWD" ]]
    }
    if enabled_forward memdex-flux-tunnel; then
        export MEMDEX_FLUX_SOCKET="$XDG_RUNTIME_DIR/memdex-flux-tunnel/flux.sock"
        if [[ ! -v MEMDEX_FLUX_FALLBACK_SOCKET ]] && enabled_forward memdex-flux-fallback-tunnel; then
            export MEMDEX_FLUX_FALLBACK_SOCKET="$XDG_RUNTIME_DIR/memdex-flux-fallback-tunnel/flux.sock"
        fi
    fi
fi
if [[ -n "${MEMDEX_LAN:-}" ]]; then
    exec .venv/bin/python -m experiments.lan
fi
exec .venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port "${PORT:-8731}" --no-access-log
