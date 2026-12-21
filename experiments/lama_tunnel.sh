#!/bin/bash
# Forward a private Worker socket into the current user's runtime directory.
set -euo pipefail
host=${1:?Specify the SSH host}
remote=${2:?Specify an absolute remote socket path}
[[ "$host" != -* && "$remote" == /* && "$remote" != *:* ]]
case ${MEMDEX_FORWARD:-lama} in
    lama) unit=memdex-lama-tunnel; file=lama.sock; endpoint=api/editor ;;
    flux) unit=memdex-flux-tunnel; file=flux.sock; endpoint=health ;;
    flux-fallback) unit=memdex-flux-fallback-tunnel; file=flux.sock; endpoint=health ;;
    *) exit 2 ;;
esac
socket="${XDG_RUNTIME_DIR:?}/$unit/$file"
if systemctl --user is-active --quiet "$unit"; then
    [[ "$(systemctl --user show "$unit" --value -p WorkingDirectory)" == "$PWD" ]]
    systemctl --user stop "$unit"
fi
systemd-run --user --collect --unit="$unit" --working-directory="$PWD" \
    --property="RuntimeDirectory=$unit" --property=RuntimeDirectoryMode=0700 \
    --property=Restart=on-failure --property=RestartSec=5 \
    /usr/bin/ssh -NT -o BatchMode=yes -o StrictHostKeyChecking=yes \
    -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -o ConnectTimeout=8 \
    -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -L "$socket:$remote" "$host"
for _ in {1..30}; do
    if curl --noproxy '*' -fs --max-time 3 --unix-socket "$socket" "http://localhost/$endpoint"; then
        printf '\n%s\n' "$socket"
        exit 0
    fi
    sleep 0.5
done
echo "Worker socket unavailable. Check journalctl --user -u $unit." >&2
exit 1
