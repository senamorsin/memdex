#!/usr/bin/env bash
# Keep the completion check local to the same computer as the SQLite database.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
unit=memdex-after-team.service
dest="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit"
if [[ "${1:-}" == stop ]]; then
    systemctl --user disable --now "$unit"
    exit 0
fi
study=$(.venv/bin/python -c 'from experiments.quality.completion import snapshot; print(snapshot()["fingerprint"])')
if [[ -f results/quality_team/finished ]]; then
    test "$(cat results/quality_team/finished)" = "$study"
    echo "Сравнение уже выполнено."
    exit 0
fi
if [[ -e "$dest" ]] && ! grep -Fxq "WorkingDirectory=$PWD" "$dest"; then
    echo "Другая рабочая папка для $unit" >&2
    exit 1
fi
mkdir -p "$(dirname "$dest")"
cat > "$dest" <<UNIT
[Unit]
Description=Memdex team completion and humor study
ConditionPathExists=!$PWD/results/quality_team/finished

[Service]
Type=exec
WorkingDirectory=$PWD
ExecStart=/usr/bin/bash experiments/quality/python.sh -u -m experiments.quality.after_team --study $study
UMask=0077
Restart=on-failure
RestartSec=60

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now "$unit"
systemctl --user is-active "$unit"
