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
config="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit.service"
if [[ $unit == memdex-flux* && ( ${MEMDEX_FORWARD_AUTOSTART:-} == 1 || -f "$config" ) ]]; then
    # Persist only the private forward. Host and socket paths stay outside Git.
    umask 077
    mkdir -p "$(dirname "$config")"
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/$unit.service"; rmdir "$tmp"' EXIT
    if [[ -e "$config" ]]; then
        grep -qxF '# Managed by Memdex flux_tunnel.sh' "$config" || {
            echo "Refusing to overwrite an unrelated service: $unit" >&2
            exit 1
        }
    fi
    unit_value() {
        local value=$1
        [[ "$value" != *$'\n'* && "$value" != *$'\r'* ]] || exit 1
        value=${value//\\/\\\\}
        value=${value//\"/\\\"}
        printf '%s' "${value//%/%%}"
    }
    work=$(unit_value "$PWD")
    target=$(unit_value "$host")
    destination=$(unit_value "$remote")
    cat > "$tmp/$unit.service" <<EOF
# Managed by Memdex flux_tunnel.sh
[Unit]
Description=Memdex private tunnel ($unit)
StartLimitIntervalSec=0

[Service]
Type=exec
WorkingDirectory=$work
RuntimeDirectory=$unit
RuntimeDirectoryMode=0700
UMask=0077
ExecStart=:/usr/bin/ssh -NT -o BatchMode=yes -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -L "%t/$unit/$file:$destination" "$target"
Restart=always
RestartSec=5s

[Install]
WantedBy=default.target
EOF
    systemd-analyze --user verify "$tmp/$unit.service"
    if ! cmp -s "$tmp/$unit.service" "$config"; then
        if [[ $(systemctl --user show "$unit" --value -p LoadState) == loaded ]]; then
            [[ $(systemctl --user show "$unit" --value -p WorkingDirectory) == "$PWD" ]]
            systemctl --user stop "$unit"
        fi
        install -m 600 "$tmp/$unit.service" "$config"
        systemctl --user daemon-reload
    fi
    systemctl --user enable --now "$unit.service"
else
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
fi
for _ in {1..30}; do
    if curl --noproxy '*' -fs --max-time 3 --unix-socket "$socket" "http://localhost/$endpoint"; then
        printf '\n%s\n' "$socket"
        exit 0
    fi
    sleep 0.5
done
echo "Worker socket unavailable. Check journalctl --user -u $unit." >&2
exit 1
