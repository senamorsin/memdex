#!/usr/bin/env bash
# Run only a local study. The existing search index and its service stay untouched.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-results}" in
  results)
    port=8735
    entry=results
    unit=memdex-results
    check=data/quality_v1/transfer.json
    page=results
    ;;
  second)
    port=8734
    entry=second
    unit=memdex-second
    check=data/quality_v1/session2.json
    page=''
    ;;
  *) echo 'Usage: bash experiments/quality/start.sh [results|second]' >&2; exit 2 ;;
esac
test -s "$check" || { echo "Не найден локальный набор $check" >&2; exit 1; }
if ! systemctl --user is-active --quiet "$unit"; then
    systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
      --property=Restart=on-failure --property=RestartSec=4 \
      /usr/bin/bash "$PWD"/experiments/quality/python.sh -m "experiments.quality.$entry"
fi
url="http://127.0.0.1:$port/"
for i in {1..60}; do
    if curl --max-time 1 --noproxy '*' -fs "${url}api/state" >/dev/null; then
        echo "${url}${page}"
        if [[ "${MEMDEX_OPEN:-1}" == 1 ]]; then xdg-open "${url}${page}"; fi
        exit 0
    fi
    sleep .25
done
journalctl --user -u "$unit" -n 10 --no-pager
exit 1
