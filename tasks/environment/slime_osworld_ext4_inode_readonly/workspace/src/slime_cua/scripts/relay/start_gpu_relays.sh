#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -a
source "${RELAY_PORTS_ENV:-${ROOT_DIR}/configs/polar/osworld_relay_ports.env}"
set +a

"${ROOT_DIR}/scripts/relay/install_azbridge.sh" >/dev/null
[[ -f "${ROOT_DIR}/.secrets/relay/${AZURE_RELAY_HC_SGLANG}.conn" ]] || "${ROOT_DIR}/scripts/relay/ensure_hybrid_connections.sh"

AZBRIDGE="${ROOT_DIR}/tools/azbridge/azbridge"
SGLANG_CONN="$(cat "${ROOT_DIR}/.secrets/relay/${AZURE_RELAY_HC_SGLANG}.conn")"
ROLLOUT_CONN="$(cat "${ROOT_DIR}/.secrets/relay/${AZURE_RELAY_HC_ROLLOUT}.conn")"
INSTANCE="${AZBRIDGE_INSTANCE_NAME:-}"
[[ "${INSTANCE}" =~ ^[A-Za-z0-9_.-]*$ ]] || { echo "invalid AZBRIDGE_INSTANCE_NAME" >&2; exit 2; }
SUFFIX="${INSTANCE:+_${INSTANCE}}"

mkdir -p "${ROOT_DIR}/logs"
CONFIG_FILE="${ROOT_DIR}/.secrets/relay/gpu${SUFFIX}_azbridge.yml"
cat >"${CONFIG_FILE}" <<EOF
LogLevel: INFO
RemoteForward:
  - RelayName: ${AZURE_RELAY_HC_SGLANG}
    ConnectionString: '${SGLANG_CONN}'
    Host: ${GPU_SGLANG_HOST}
    HostPort: ${GPU_SGLANG_PORT}
LocalForward:
  - RelayName: ${AZURE_RELAY_HC_ROLLOUT}
    ConnectionString: '${ROLLOUT_CONN}'
    BindAddress: ${GPU_ROLLOUT_LOCAL_HOST}
    BindPort: ${GPU_ROLLOUT_LOCAL_PORT}
EOF
chmod 600 "${CONFIG_FILE}"

echo "GPU Relay forwards:"
echo "  expose SGLang ${GPU_SGLANG_HOST}:${GPU_SGLANG_PORT} via HC ${AZURE_RELAY_HC_SGLANG}"
echo "  listen for rollout on ${GPU_ROLLOUT_LOCAL_HOST}:${GPU_ROLLOUT_LOCAL_PORT} via HC ${AZURE_RELAY_HC_ROLLOUT}"

exec "${AZBRIDGE}" -f "${CONFIG_FILE}" >"${ROOT_DIR}/logs/azbridge_gpu${SUFFIX}.log" 2>&1
