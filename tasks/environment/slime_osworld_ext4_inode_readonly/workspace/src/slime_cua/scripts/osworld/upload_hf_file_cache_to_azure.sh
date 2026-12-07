#!/usr/bin/env bash
# Upload a local OSWorld HF file-cache mirror to Azure Blob with azcopy.
#
# Required env:
#   OSWORLD_FILE_CACHE_LOCAL_ROOT=/path/to/local/mirror
#   OSWORLD_FILE_CACHE_AZURE_BASE_URL=https://<acct>.blob.core.windows.net/<container>/<prefix>
#   OSWORLD_FILE_CACHE_AZURE_SAS_TOKEN='?...'
#
# After upload, use the same BASE_URL/SAS_TOKEN env vars for rollout.

set -euo pipefail

LOCAL_ROOT="${OSWORLD_FILE_CACHE_LOCAL_ROOT:?set local mirror root}"
BASE_URL="${OSWORLD_FILE_CACHE_AZURE_BASE_URL:?set Azure blob base URL/prefix}"
SAS_TOKEN="${OSWORLD_FILE_CACHE_AZURE_SAS_TOKEN:-${OSWORLD_FILE_CACHE_SAS_TOKEN:-}}"

command -v azcopy >/dev/null || {
  echo "azcopy not found; install it or use Azure CLI upload-batch" >&2
  exit 127
}

if [[ ! -d "${LOCAL_ROOT}" ]]; then
  echo "local mirror root does not exist: ${LOCAL_ROOT}" >&2
  exit 2
fi

BASE_URL="${BASE_URL%/}"
if [[ -n "${SAS_TOKEN}" ]]; then
  if [[ "${SAS_TOKEN}" == \?* ]]; then
    DEST="${BASE_URL}/${SAS_TOKEN}"
  elif [[ "${SAS_TOKEN}" == \&* ]]; then
    DEST="${BASE_URL}/?${SAS_TOKEN:1}"
  else
    DEST="${BASE_URL}/?${SAS_TOKEN}"
  fi
else
  DEST="${BASE_URL}/"
fi

echo "Uploading ${LOCAL_ROOT} -> ${BASE_URL}/"
azcopy copy "${LOCAL_ROOT}/*" "${DEST}" --recursive=true --overwrite=ifSourceNewer
