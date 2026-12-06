#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

GX10_HOST="${GX10_HOST:-192.168.100.11}"
GX10_SSH_USER="${GX10_SSH_USER:-$(id -un)}"
CONTAINER_NAME="${TP2_CONTAINER_NAME:-qwen4-35b-a3b-fp8-tp2}"

echo "Stopping ${CONTAINER_NAME} on gb10..."
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

echo "Stopping ${CONTAINER_NAME} on gx10 (${GX10_HOST})..."
ssh -o BatchMode=yes -o ConnectTimeout=5 "${GX10_SSH_USER}@${GX10_HOST}" \
  "docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1 || true"

echo "Stopped ${CONTAINER_NAME} on gb10 and ${GX10_HOST}."
