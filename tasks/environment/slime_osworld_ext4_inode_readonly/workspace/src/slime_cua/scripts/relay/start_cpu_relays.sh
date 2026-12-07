#!/usr/bin/env bash
set -euo pipefail

# CPU coordinator Relay entrypoint for the shared-rollout multi-CPU topology.
# It starts:
#   1) LocalForward  sglang-inf  -> local 127.0.0.1:18000
#   2) RemoteForward rollout-ctl -> local Polar rollout server 127.0.0.1:8080
#
# On additional CPU gateway-only machines, use start_cpu_sglang_relay.sh
# instead so only the coordinator exposes rollout-ctl.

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
CONFIG_FILE="${ROOT_DIR}/.secrets/relay/cpu${SUFFIX}_azbridge.yml"
cat >"${CONFIG_FILE}" <<EOF
LogLevel: INFO
LocalForward:
  - RelayName: ${AZURE_RELAY_HC_SGLANG}
    ConnectionString: '${SGLANG_CONN}'
    BindAddress: ${CPU_SGLANG_LOCAL_HOST}
    BindPort: ${CPU_SGLANG_LOCAL_PORT}
RemoteForward:
  - RelayName: ${AZURE_RELAY_HC_ROLLOUT}
    ConnectionString: '${ROLLOUT_CONN}'
    Host: ${CPU_ROLLOUT_HOST}
    HostPort: ${CPU_ROLLOUT_PORT}
EOF
chmod 600 "${CONFIG_FILE}"

echo "CPU Relay forwards:"
echo "  listen for SGLang on ${CPU_SGLANG_LOCAL_HOST}:${CPU_SGLANG_LOCAL_PORT} via HC ${AZURE_RELAY_HC_SGLANG}"
echo "  expose rollout ${CPU_ROLLOUT_HOST}:${CPU_ROLLOUT_PORT} via HC ${AZURE_RELAY_HC_ROLLOUT}"

exec "${AZBRIDGE}" -f "${CONFIG_FILE}" >"${ROOT_DIR}/logs/azbridge_cpu${SUFFIX}.log" 2>&1
