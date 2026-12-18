#!/bin/bash
# Add the Ubuntu 24.04 headers to this project's Triton builds only.
set -euo pipefail
dir=.nf4-libs/headers
if [[ -f /usr/include/python3.12/Python.h || -f "$dir/usr/include/python3.12/Python.h" ]]; then exit 0; fi
mkdir -p "$dir"
fname=$(apt-cache show libpython3.12-dev | awk '/^Filename:/{if(!n++) print $2}')
sha=$(apt-cache show libpython3.12-dev | awk '/^SHA256:/{if(!n++) print $2}')
test -n "$sha"
for host in archive.ubuntu.com security.ubuntu.com ru.archive.ubuntu.com; do
  if curl --max-time 100 -sSfL "https://$host/ubuntu/$fname" -o "$dir/python.deb" &&
      echo "$sha  $dir/python.deb" | sha256sum --check; then
      dpkg-deb -x "$dir/python.deb" "$dir"
      exit 0
  fi
done
exit 1
