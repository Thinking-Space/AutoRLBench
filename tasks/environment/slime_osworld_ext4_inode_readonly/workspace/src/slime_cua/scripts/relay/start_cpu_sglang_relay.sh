#!/usr/bin/env bash
set -euo pipefail

# Start only the CPU-side SGLang inference forward.
#
# Use this on additional CPU gateway machines in the multi-CPU topology:
#   GPU SGLang/router :30000 --Relay--> local CPU listener :18000
#
# Do NOT start rollout-ctl here.  In the shared-rollout topology, only the
# coordinator CPU machine exposes the Polar rollout server over rollout-ctl.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -a
source "${RELAY_PORTS_ENV:-${ROOT_DIR}/configs/polar/osworld_relay_ports.env}"
set +a

"${ROOT_DIR}/scripts/relay/install_azbridge.sh" >/dev/null
[[ -f "${ROOT_DIR}/.secrets/relay/${AZURE_RELAY_HC_SGLANG}.conn" ]] || "${ROOT_DIR}/scripts/relay/ensure_hybrid_connections.sh"

AZBRIDGE="${ROOT_DIR}/tools/azbridge/azbridge"
SGLANG_CONN="$(cat "${ROOT_DIR}/.secrets/relay/${AZURE_RELAY_HC_SGLANG}.conn")"
INSTANCE="${AZBRIDGE_INSTANCE_NAME:-}"
[[ "${INSTANCE}" =~ ^[A-Za-z0-9_.-]*$ ]] || { echo "invalid AZBRIDGE_INSTANCE_NAME" >&2; exit 2; }
SUFFIX="${INSTANCE:+_${INSTANCE}}"

mkdir -p "${ROOT_DIR}/logs"
CONFIG_FILE="${ROOT_DIR}/.secrets/relay/cpu_sglang${SUFFIX}_azbridge.yml"
cat >"${CONFIG_FILE}" <<EOF
LogLevel: INFO
LocalForward:
  - RelayName: ${AZURE_RELAY_HC_SGLANG}
    ConnectionString: '${SGLANG_CONN}'
    BindAddress: ${CPU_SGLANG_LOCAL_HOST}
    BindPort: ${CPU_SGLANG_LOCAL_PORT}
EOF
chmod 600 "${CONFIG_FILE}"

echo "CPU SGLang Relay forward:"
echo "  listen for SGLang on ${CPU_SGLANG_LOCAL_HOST}:${CPU_SGLANG_LOCAL_PORT} via HC ${AZURE_RELAY_HC_SGLANG}"
echo "  log: ${ROOT_DIR}/logs/azbridge_cpu_sglang${SUFFIX}.log"

exec "${AZBRIDGE}" -f "${CONFIG_FILE}" >"${ROOT_DIR}/logs/azbridge_cpu_sglang${SUFFIX}.log" 2>&1
