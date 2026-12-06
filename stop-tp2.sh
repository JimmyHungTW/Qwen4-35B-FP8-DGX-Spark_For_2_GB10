#!/usr/bin/env bash
# Stop and remove the TP=2 containers on Rank 0 and the worker node.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cd "$SCRIPT_DIR"
[[ -f ./.env ]] && { set -a; source ./.env; set +a; }

WORKER_HOST="${WORKER_HOST:-192.168.100.11}"
WORKER_SSH_USER="${WORKER_SSH_USER:-$(id -un)}"
TP2_CONTAINER_NAME="${TP2_CONTAINER_NAME:-qwen4-35b-a3b-fp8-tp2}"

echo "Stopping ${TP2_CONTAINER_NAME} on Rank 0..."
docker rm -f "$TP2_CONTAINER_NAME" >/dev/null 2>&1 || true

echo "Stopping ${TP2_CONTAINER_NAME} on worker (${WORKER_HOST})..."
ssh -o BatchMode=yes -o ConnectTimeout=5 "${WORKER_SSH_USER}@${WORKER_HOST}" \
  "docker rm -f '$TP2_CONTAINER_NAME' >/dev/null 2>&1 || true"

echo "Stopped ${TP2_CONTAINER_NAME} on Rank 0 and ${WORKER_HOST}."
