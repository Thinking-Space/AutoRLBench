#!/usr/bin/env bash
set -euo pipefail

VERSION="${AZBRIDGE_VERSION:-0.16.1}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST_DIR="${ROOT_DIR}/tools/azbridge"
BIN="${DEST_DIR}/azbridge"

if [[ -x "${BIN}" ]]; then
  "${BIN}" --help >/dev/null
  echo "azbridge already installed at ${BIN}"
  exit 0
fi

mkdir -p "${DEST_DIR}"
TARBALL="/tmp/azbridge.${VERSION}.linux-x64.tar.gz"
URL="https://github.com/Azure/azure-relay-bridge/releases/download/v${VERSION}/azbridge.${VERSION}.linux-x64.tar.gz"
if command -v curl >/dev/null 2>&1; then
  curl -L --fail --retry 3 -o "${TARBALL}" "${URL}"
else
  python - "${URL}" "${TARBALL}" <<'PY'
import sys
import urllib.request

url, dest = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(url, timeout=60) as response, open(dest, "wb") as f:
    while True:
        chunk = response.read(1024 * 1024)
        if not chunk:
            break
        f.write(chunk)
PY
fi
tar -xzf "${TARBALL}" -C "${DEST_DIR}"
chmod +x "${BIN}"
"${BIN}" --help >/dev/null
echo "installed azbridge ${VERSION} at ${BIN}"
