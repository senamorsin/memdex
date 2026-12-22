#!/bin/bash
# Called once by the user manager. Each child remains independently stoppable.
set -euo pipefail
cd -P -- "$(dirname -- "$0")/.."

start_missing() {
    local unit=$1 state
    shift
    state=$(systemctl --user show "$unit.service" --value -p ActiveState) || return 1
    case "$state" in
        inactive|failed) "$@" ;;
        active|activating|reloading|refreshing|deactivating) echo "Skipping $unit ($state)" ;;
        *) echo "Unexpected state of $unit: $state" >&2; return 1 ;;
    esac
}

start_model() {
    local unit=$1
    shift
    systemd-run --user --collect --unit="$unit" --working-directory="$PWD" \
        --property=Restart=always --property=RestartSec=10 \
        --setenv=LLAMA_DIR="${LLAMA_DIR:?Run autostart-install.sh first}" \
        /bin/bash "$PWD/experiments/meme_ideas.sh" "$@"
}

forward_available() {
    local unit=$1.service
    # SSH may not have created its socket yet. Never start a second tunnel.
    { systemctl --user is-enabled --quiet "$unit" 2>/dev/null ||
        systemctl --user is-active --quiet "$unit"; } &&
        [[ $(systemctl --user show "$unit" --value -p WorkingDirectory) == "$PWD" ]]
}

start_web() {
    local runtime=${XDG_RUNTIME_DIR:?}
    export MEMDEX_EDITOR=lama MEMDEX_LAMA_DEVICE=cpu MEMDEX_LAMA_WORKERS=1 MEMDEX_LAMA_THREADS=4
    if forward_available memdex-lama-tunnel; then
        export MEMDEX_LAMA_SOCKET="$runtime/memdex-lama-tunnel/lama.sock"
    fi
    if forward_available memdex-flux-tunnel; then
        export MEMDEX_FLUX_SOCKET="$runtime/memdex-flux-tunnel/flux.sock"
        if forward_available memdex-flux-fallback-tunnel; then
            export MEMDEX_FLUX_FALLBACK_SOCKET="$runtime/memdex-flux-fallback-tunnel/flux.sock"
        fi
    fi
    /bin/bash experiments/local.sh full gpu local
}

# One unavailable model must not prevent the other services from starting.
status=0
start_missing memdex-ideas start_model memdex-ideas || status=1
start_missing memdex-writer start_model memdex-writer gemma || status=1
start_missing memdex-web start_web || status=1
start_missing memdex-uptime systemd-run --user --collect --unit=memdex-uptime \
    --working-directory="$PWD" --property=Restart=always --property=RestartSec=10 \
    "$PWD/.venv/bin/python" -m experiments.uptime --watch || status=1
if [[ -f results/generation_study/20.json && -f results/generation_study/20.png ]]; then
    start_missing memdex-blind-page systemd-run --user --collect --unit=memdex-blind-page \
        --working-directory="$PWD" --property=Restart=on-failure --property=RestartSec=10 \
        "$PWD/.venv/bin/python" -m uvicorn experiments.quality.study_server:app \
        --host 127.0.0.1 --port 8742 --no-access-log || status=1
fi
if [[ -f results/generation_study_2/20.json && -f results/generation_study_2/20.png ]]; then
    start_missing memdex-blind2-page systemd-run --user --collect --unit=memdex-blind2-page \
        --working-directory="$PWD" --property=Restart=on-failure --property=RestartSec=10 \
        --setenv=MEMDEX_STUDY=second "$PWD/.venv/bin/python" -m uvicorn experiments.quality.study_server:app \
        --host 127.0.0.1 --port 8743 --no-access-log || status=1
fi
exit "$status"
