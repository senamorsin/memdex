#!/usr/bin/env bash
# Open the local single-rater app, starting it on demand after a reboot.
set -euo pipefail
cd "$(dirname "$0")/.."
url=http://127.0.0.1:8733/
test -s data/quality_pilot/manifest.json || { echo "Не найдена подборка data/quality_pilot/manifest.json" >&2; exit 1; }
if ! systemctl --user is-active --quiet memdex-rating; then
    systemd-run --user --unit=memdex-rating --collect --working-directory="$PWD" \
      --property=Restart=on-failure --property=RestartSec=4 \
      "$PWD"/.venv/bin/python -m experiments.quality_rating
fi
for i in {1..30}; do
    if curl -fs --max-time 1 --noproxy '*' "${url}api/state" >/dev/null; then
        echo "$url"
        xdg-open "$url"
        exit 0
    fi
    sleep .25
done
journalctl --user -u memdex-rating -n 10 --no-pager
exit 1
