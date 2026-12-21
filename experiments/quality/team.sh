#!/usr/bin/env bash
# Serve only the invited questionnaires on Wi-Fi. Keep the organizer on loopback.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
unit=memdex-team
panel=http://127.0.0.1:8738/
if systemctl --user is-active --quiet "$unit"; then
  [[ "$(systemctl --user show "$unit" --value -p WorkingDirectory)" == "$PWD" ]]
  active=yes
else
  active=no
fi
case "${1:-start}" in
  stop) if [[ "$active" == yes ]]; then systemctl --user stop "$unit"; fi; exit 0 ;;
  start) ;;
  *) echo "Usage: bash experiments/quality/team.sh [start|stop]" >&2; exit 2 ;;
esac
address=$(.venv/bin/python -m experiments.lan --address)
check_panel() {
  curl --noproxy '*' -sf --max-time 2 "${panel}api/team" | .venv/bin/python -c '
import json, sys
from urllib.parse import urlsplit
data = json.load(sys.stdin)
assert len(data["participants"]) == 5 and data["images"] == 600
assert all(urlsplit(row["url"]).hostname == sys.argv[1] and row["total"] == 200 for row in data["participants"])
' "${address%/*}" 2>/dev/null
}
if [[ "$active" == yes ]]; then
  if ! check_panel; then systemctl --user restart "$unit"; fi
else
  if [[ ! -s data/quality_team/manifest.json ]]; then
    bash experiments/quality/python.sh -m experiments.quality.team_sample
  fi
  systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
    --property=UMask=0077 --property=Restart=on-failure --property=RestartSec=5 \
    /usr/bin/bash "$PWD"/experiments/quality/python.sh -m experiments.quality.team
fi
for i in {1..100}; do
  if check_panel; then
    echo "$panel"
    if [[ "${MEMDEX_OPEN:-1}" == 1 ]]; then xdg-open "$panel"; fi
    exit 0
  fi
  sleep .3
done
journalctl --user -u "$unit" -n 12 --no-pager
exit 1
