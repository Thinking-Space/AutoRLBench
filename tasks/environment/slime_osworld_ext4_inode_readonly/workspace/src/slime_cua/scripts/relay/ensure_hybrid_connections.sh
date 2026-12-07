#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -a
source "${RELAY_PORTS_ENV:-${ROOT_DIR}/configs/polar/osworld_relay_ports.env}"
set +a

SECRETS_DIR="${ROOT_DIR}/.secrets/relay"
mkdir -p "${SECRETS_DIR}"
chmod 700 "${ROOT_DIR}/.secrets" "${SECRETS_DIR}"

az account set --subscription "${AZURE_SUBSCRIPTION_ID}"

ensure_one() {
  local hc="$1"
  echo "Ensuring Hybrid Connection ${hc} in ${AZURE_RELAY_NAMESPACE}/${AZURE_RELAY_RESOURCE_GROUP}"
  az relay hyco create \
    --resource-group "${AZURE_RELAY_RESOURCE_GROUP}" \
    --namespace-name "${AZURE_RELAY_NAMESPACE}" \
    --name "${hc}" \
    --requires-client-authorization true \
    -o none 2>/dev/null || true

  az relay hyco authorization-rule create \
    --resource-group "${AZURE_RELAY_RESOURCE_GROUP}" \
    --namespace-name "${AZURE_RELAY_NAMESPACE}" \
    --hybrid-connection-name "${hc}" \
    --name "${AZURE_RELAY_RULE}" \
    --rights Listen Send \
    -o none 2>/dev/null || true

  local conn
  conn="$(az relay hyco authorization-rule keys list \
    --resource-group "${AZURE_RELAY_RESOURCE_GROUP}" \
    --namespace-name "${AZURE_RELAY_NAMESPACE}" \
    --hybrid-connection-name "${hc}" \
    --name "${AZURE_RELAY_RULE}" \
    --query primaryConnectionString -o tsv)"
  umask 077
  printf '%s' "${conn}" > "${SECRETS_DIR}/${hc}.conn"
  az relay hyco show \
    --resource-group "${AZURE_RELAY_RESOURCE_GROUP}" \
    --namespace-name "${AZURE_RELAY_NAMESPACE}" \
    --name "${hc}" \
    --query '{name:name,requiresClientAuthorization:requiresClientAuthorization,listenerCount:listenerCount}' \
    -o json
}

ensure_one "${AZURE_RELAY_HC_SGLANG}"
ensure_one "${AZURE_RELAY_HC_ROLLOUT}"

echo "Connection strings written under ${SECRETS_DIR} (gitignored)."
