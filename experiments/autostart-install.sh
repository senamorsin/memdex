#!/bin/bash
# Install only the login trigger. Keep the web and model names free for systemd-run.
set -euo pipefail
cd -P -- "$(dirname -- "$0")/.."
umask 077
unit=memdex-start.service
dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
path="$dir/$unit"
marker='# Managed by Memdex autostart-install.sh'

fail() {
    echo "$*" >&2
    exit 1
}

if [[ -z ${LLAMA_DIR:-} ]]; then
    ollama=$(command -v ollama) || fail "Set LLAMA_DIR to the directory containing llama-server."
    LLAMA_DIR="$(dirname -- "$(readlink -f -- "$ollama")")/../lib/ollama"
fi
[[ -x $LLAMA_DIR/llama-server ]] || fail "Missing executable: $LLAMA_DIR/llama-server"
bin=$(realpath -- "$LLAMA_DIR")
[[ "$PWD$bin" != *$'\n'* && "$PWD$bin" != *$'\r'* ]] || fail "Unsupported path"
work=${PWD//%/%%}
bin=${bin//\\/\\\\}
bin=${bin//\"/\\\"}
bin=${bin//%/%%}

# Refuse to shadow a system-wide unit, an alias or another checkout.
fragment=$(systemctl --user show "$unit" --value -p FragmentPath)
[[ -z $fragment || $fragment == "$path" ]] || fail "$unit already exists at $fragment"
if [[ -e $path || -L $path ]]; then
    [[ -f $path && ! -L $path ]] &&
        grep -Fxq -- "$marker" "$path" &&
        grep -Fxq -- "WorkingDirectory=$work" "$path" ||
        fail "Refusing to overwrite an unrelated service: $path"
fi

mkdir -p -- "$dir"
tmp=$(mktemp -d "$dir/.autostart.XXXXXXXX")
trap 'rm -f -- "$tmp/$unit"; rmdir -- "$tmp"' EXIT
cat > "$tmp/$unit" <<EOF
$marker
[Unit]
Description=Start the local Memdex website and text models

[Service]
Type=oneshot
TimeoutStartSec=5min
WorkingDirectory=$work
Environment="LLAMA_DIR=$bin"
ExecStart=/bin/bash experiments/autostart.sh

[Install]
WantedBy=default.target
EOF
systemd-analyze --user verify "$tmp/$unit"
if ! cmp -s -- "$tmp/$unit" "$path"; then
    mv -T -- "$tmp/$unit" "$path"
    systemctl --user daemon-reload
fi
systemctl --user enable "$unit"
