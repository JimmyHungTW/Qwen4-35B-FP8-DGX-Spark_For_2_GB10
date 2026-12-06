#!/usr/bin/env bash
# Launch or restart Qwen4-35B-A3B-FP8 / Cyber-Frost-35B-FP8 across 2x DGX Spark (TP=2) over ConnectX-7 RoCE.
#
# Usage: ./start-tp2.sh [restart]
#   DRY_RUN=1 ./start-tp2.sh   # Verify preflight & print docker commands without starting containers
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cd "$SCRIPT_DIR"
source ./scripts/config.sh

SINGLE_CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-fp8}"
ACTION="${1:-start}"
DRY_RUN="${DRY_RUN:-0}"

IMAGE="${TP2_IMAGE:-tensorfold:source-roce}"
TP2_CONTAINER_NAME="${TP2_CONTAINER_NAME:-qwen4-35b-a3b-fp8-tp2}"
SERVED_NAME="${TP2_MODEL_NAME:-$SERVED_NAME}"

RANK0_IP="${RANK0_IP:-192.168.100.10}"
WORKER_HOST="${WORKER_HOST:-192.168.100.11}"
WORKER_SSH_USER="${WORKER_SSH_USER:-$(id -un)}"
MASTER_PORT="${TP2_MASTER_PORT:-29551}"

TP2_PARALLEL="${TP2_PARALLEL:-16}"
TP2_MEMORY_RESERVE_GIB="${TP2_MEMORY_RESERVE_GIB:-$MEMORY_RESERVE_GIB}"
TP2_SHARD_HEAD="${TP2_SHARD_HEAD:-1}"
TP2_DECODE_GRAPH="${TP2_DECODE_GRAPH:-1}"
TP2_WINDOW_GRAPH="${TP2_WINDOW_GRAPH:-1}"
TP2_TABLE_WARM="${TP2_TABLE_WARM:-1}"
TP2_PLE_IO="${TP2_PLE_IO:-mmap}"

TP2_NCCL_HCA="${TP2_NCCL_HCA:-rocep1s0f1,roceP2p1s0f1}"
TP2_NCCL_GID_INDEX="${TP2_NCCL_GID_INDEX:-3}"
TP2_NCCL_IFACE="${TP2_NCCL_IFACE:-enp1s0f1np1}"
TP2_NCCL_CHANNELS="${TP2_NCCL_CHANNELS:-4}"

AUTO_STOP_CONFLICTS="${AUTO_STOP_CONFLICTS:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-300}"
MIN_MEM_GIB="${TP2_MIN_MEM_GIB:-45}"

STATE_ABS="$(readlink -f "$STATE_DIR" 2>/dev/null || printf '%s/.state' "$SCRIPT_DIR")"
SHA_FILE="${TP2_SHA_FILE:-$STATE_ABS/checkpoint-tp2.sha256}"
RANK0_KEY="${TP2_RANK0_KEY:-$STATE_ABS/rank.key}"
WORKER_KEY="${TP2_WORKER_KEY:-/home/${WORKER_SSH_USER}/.state/qwen4-tp2-rank.key}"
TP2_MODEL_DIR="${TP2_MODEL_DIR:-$HOME/models/qwen4-tp2-export}"
TP2_WORKER_PLE_DIR="${TP2_WORKER_PLE_DIR:-/home/${WORKER_SSH_USER}/models/qwen4-tp2-ple}"
TP2_WORKER_NFS_VOL="${TP2_WORKER_NFS_VOL:-qwen4-tp2-nfs}"
TP2_PLE_SHARD_START="${TP2_PLE_SHARD_START:-1}"
TP2_PLE_SHARD_END="${TP2_PLE_SHARD_END:-11}"
TP2_PLE_SHARD_TOTAL="${TP2_PLE_SHARD_TOTAL:-33}"

ssh_worker() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "${WORKER_SSH_USER}@${WORKER_HOST}" "$@"
}

[[ -d "$TP2_MODEL_DIR" ]] || die "Missing Rank 0 model directory: $TP2_MODEL_DIR"
[[ -f "$TP2_MODEL_DIR/config.json" && -f "$TP2_MODEL_DIR/model.safetensors.index.json" ]] || \
  die "Model directory $TP2_MODEL_DIR must contain real (non-symlink) config.json and model.safetensors.index.json"

mkdir -p "$STATE_ABS"
if [[ ! -s "$SHA_FILE" ]]; then
  {
    sha256sum "$TP2_MODEL_DIR/config.json" "$TP2_MODEL_DIR/model.safetensors.index.json"
    stat -c '%n %s' "$TP2_MODEL_DIR"/*.safetensors | sort
  } | sha256sum | awk '{print $1}' > "$SHA_FILE"
fi
CHECKPOINT_SHA256="$(tr -d '[:space:]' < "$SHA_FILE")"
[[ "$CHECKPOINT_SHA256" =~ ^[0-9a-f]{64}$ ]] || die "Invalid 64-hex checkpoint sha256 in $SHA_FILE"
[[ -s "$RANK0_KEY" ]] || die "Missing rank secret key on Rank 0: $RANK0_KEY"

RANK0_IMG_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE" 2>/dev/null || true)"
WORKER_IMG_ID="$(ssh_worker "docker image inspect --format '{{.Id}}' '$IMAGE' 2>/dev/null || true")"
[[ -n "$RANK0_IMG_ID" && -n "$WORKER_IMG_ID" ]] || \
  die "Image '$IMAGE' missing (rank0='$RANK0_IMG_ID', worker='$WORKER_IMG_ID')"
[[ "$RANK0_IMG_ID" == "$WORKER_IMG_ID" ]] || \
  die "Image ID mismatch between Rank 0 ($RANK0_IMG_ID) and Worker ($WORKER_IMG_ID)"

RANK0_KEY_SHA="$(sha256sum "$RANK0_KEY" | awk '{print $1}')"
WORKER_KEY_SHA="$(ssh_worker "test -s '$WORKER_KEY' && sha256sum '$WORKER_KEY' | awk '{print \$1}'" || true)"
[[ -n "$WORKER_KEY_SHA" && "$RANK0_KEY_SHA" == "$WORKER_KEY_SHA" ]] || \
  die "Rank secret key missing or mismatched between Rank 0 ($RANK0_KEY) and Worker ($WORKER_KEY)"

ssh_worker "docker volume inspect '$TP2_WORKER_NFS_VOL' >/dev/null 2>&1" || \
  die "Docker NFS volume '$TP2_WORKER_NFS_VOL' missing on worker ($WORKER_HOST)"

PLE_MOUNTS=()
TOTAL_FMT="$(printf '%05d' "$TP2_PLE_SHARD_TOTAL")"
for n in $(seq "$TP2_PLE_SHARD_START" "$TP2_PLE_SHARD_END"); do
  SHARD_FILE="$(printf 'model-%05d-of-%s.safetensors' "$n" "$TOTAL_FMT")"
  ssh_worker "test -f '${TP2_WORKER_PLE_DIR}/${SHARD_FILE}'" || \
    die "Missing local PLE shard on worker ($WORKER_HOST): ${TP2_WORKER_PLE_DIR}/${SHARD_FILE}"
  PLE_MOUNTS+=(-v "${TP2_WORKER_PLE_DIR}/${SHARD_FILE}:/model/${SHARD_FILE}:ro")
done

COMMON_ENV_ARGS=(
  -e "NCCL_IB_DISABLE=0"
  -e "NCCL_IB_HCA=${TP2_NCCL_HCA}"
  -e "NCCL_IB_GID_INDEX=${TP2_NCCL_GID_INDEX}"
  -e "NCCL_SOCKET_IFNAME=${TP2_NCCL_IFACE}"
  -e "NCCL_CROSS_NIC=${TP2_NCCL_CROSS_NIC:-0}"
  -e "NCCL_P2P_DISABLE=1"
  -e "NCCL_SHM_DISABLE=1"
  -e "NCCL_MIN_NCHANNELS=${TP2_NCCL_CHANNELS}"
  -e "NCCL_MAX_NCHANNELS=${TP2_NCCL_CHANNELS}"
  -e "TENSORFOLD_MEMORY_RESERVE_GIB=${TP2_MEMORY_RESERVE_GIB}"
  -e "TENSORFOLD_CHECKPOINT_SHA256=${CHECKPOINT_SHA256}"
  -e "TENSORFOLD_PREFILL_SHARE=${PREFILL_SHARE}"
  -e "TF_RANK_SECRET_FILE=/run/secrets/rank.key"
  -e "TF_FLASHNEXT_KV_PAGES=${KV_PAGES}"
  -e "TF_FLASHNEXT_KV_PAGES_ALL=${KV_PAGES_ALL}"
  -e "TF_FLASHNEXT_FUSED_SPLIT=${FUSED_SPLIT}"
  -e "TF_FLASHNEXT_DENSE_FP8=${DENSE_FP8}"
  -e "TF_FLASHNEXT_MOE_DECODE_FP8=${MOE_DECODE_FP8}"
  -e "TF_FLASHNEXT_DRAFTS=${MTP_DRAFTS}"
  -e "TF_FLASHNEXT_DRAFTS_GREEDY=${MTP_DRAFTS_GREEDY}"
  -e "TF_FLASHNEXT_DECODE_GRAPH=${TP2_DECODE_GRAPH}"
  -e "TF_FLASHNEXT_SHARD_HEAD=${TP2_SHARD_HEAD}"
  -e "TF_FLASHNEXT_TP_WINDOW_GRAPH=${TP2_WINDOW_GRAPH}"
  -e "TF_FLASHNEXT_WINDOW_GRAPH_PARITY=${WINDOW_GRAPH_PARITY}"
  -e "TF_FLASHNEXT_PREFILL_MTP_LEAN=${PREFILL_MTP_LEAN}"
  -e "TF_FLASHNEXT_GDN_CHAIN_TPR=${GDN_CHAIN_TPR}"
  -e "TF_FLASHNEXT_ATTN_LANES=${ATTN_LANES}"
  -e "TF_FLASHNEXT_POOLED_FP8=${POOLED_FP8}"
  -e "TF_FLASHNEXT_CONFIDENCE=${MTP_CONFIDENCE}"
  -e "TF_FLASHNEXT_GATHER_EARLY=${GATHER_EARLY}"
  -e "TF_FLASHNEXT_HEAD_FP8=${HEAD_FP8}"
  -e "TF_QMMF_HALF_BN=${QMMF_HALF_BN}"
  -e "TF_FLASHNEXT_CHUNK=${CHUNK}"
  -e "TF_FLASHNEXT_GRAPH_TAIL=${GRAPH_TAIL}"
  -e "TF_FLASHNEXT_WARM_AHEAD=${WARM_AHEAD}"
  -e "TF_FLASHNEXT_TABLE_WARM=${TP2_TABLE_WARM}"
  -e "TF_FLASHNEXT_PLE_IO=${TP2_PLE_IO}"
  -e "TF_FLASHNEXT_HC_FP8=${HC_FP8}"
)
[[ -n "${TP2_NCCL_PROTO:-}" ]] && COMMON_ENV_ARGS+=(-e "NCCL_PROTO=${TP2_NCCL_PROTO}")
[[ -n "${NCCL_DEBUG:-}" ]] && COMMON_ENV_ARGS+=(-e "NCCL_DEBUG=${NCCL_DEBUG}")
[[ -n "${TENSORFOLD_API_KEY:-}" ]] && COMMON_ENV_ARGS+=(-e "TENSORFOLD_API_KEY=${TENSORFOLD_API_KEY}")

COMMON_DOCKER_FLAGS=(
  -d
  --name "$TP2_CONTAINER_NAME"
  --gpus all
  --network host
  --ipc host
  --ulimit memlock=-1:-1
  --cap-add=IPC_LOCK
  --device=/dev/infiniband
  --restart unless-stopped
)

COMMON_SERVE_ARGS=(
  serve /model
  --name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --context "$CONTEXT"
  --kv-cache "$KV_DTYPE"
  --parallel "$TP2_PARALLEL"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --backend cuda
  --tp 2
  --master "$RANK0_IP"
  --master-port "$MASTER_PORT"
  --rank-secret /run/secrets/rank.key
)
[[ "$THINKING" == "1" ]] && COMMON_SERVE_ARGS+=(--thinking) || COMMON_SERVE_ARGS+=(--no-thinking)
[[ "$DRAFTS" == "0" ]] && COMMON_SERVE_ARGS+=(--no-drafts)
[[ "$VISION" == "1" ]] && COMMON_SERVE_ARGS+=(--vision --vision-max-images "$VISION_MAX_IMAGES")

RANK0_CMD=(
  docker run
  "${COMMON_DOCKER_FLAGS[@]}"
  "${COMMON_ENV_ARGS[@]}"
  -v "${TP2_MODEL_DIR}:/model:ro"
  -v "${RANK0_KEY}:/run/secrets/rank.key:ro"
  "$IMAGE"
  "${COMMON_SERVE_ARGS[@]}"
  --rank 0
)

RANK1_CMD=(
  docker run
  "${COMMON_DOCKER_FLAGS[@]}"
  "${COMMON_ENV_ARGS[@]}"
  -v "${TP2_WORKER_NFS_VOL}:/model:ro"
  -v "${WORKER_KEY}:/run/secrets/rank.key:ro"
  "${PLE_MOUNTS[@]}"
  "$IMAGE"
  "${COMMON_SERVE_ARGS[@]}"
  --rank 1
)

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY_RUN=1 preflight OK:"
  echo "  IMAGE=$IMAGE ($RANK0_IMG_ID)"
  echo "  CHECKPOINT_SHA256=$CHECKPOINT_SHA256"
  echo "  ACTION=$ACTION"
  printf '  RANK0:'; printf ' %q' "${RANK0_CMD[@]}"; echo
  printf '  RANK1:'; printf ' %q' "${RANK1_CMD[@]}"; echo
  exit 0
fi

if [[ "$ACTION" == "restart" ]]; then
  log "Restarting ${TP2_CONTAINER_NAME} on Rank 0 and ${WORKER_HOST}..."
  docker rm -f "$TP2_CONTAINER_NAME" >/dev/null 2>&1 || true
  ssh_worker "docker rm -f '$TP2_CONTAINER_NAME' >/dev/null 2>&1 || true"
fi

if [[ "$AUTO_STOP_CONFLICTS" == "1" ]]; then
  if docker ps -a --format '{{.Names}}' | grep -qx "$SINGLE_CONTAINER_NAME"; then
    log "Stopping single-GPU container ${SINGLE_CONTAINER_NAME} on Rank 0..."
    docker rm -f "$SINGLE_CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  docker rm -f "$TP2_CONTAINER_NAME" >/dev/null 2>&1 || true
  ssh_worker "docker rm -f '$TP2_CONTAINER_NAME' >/dev/null 2>&1 || true"
fi

RANK0_AVAIL_GIB="$(awk '/MemAvailable/ {printf "%d", $2/1024/1024}' /proc/meminfo)"
WORKER_AVAIL_GIB="$(ssh_worker "awk '/MemAvailable/ {printf \"%d\", \$2/1024/1024}' /proc/meminfo")"
if (( WORKER_AVAIL_GIB < MIN_MEM_GIB )); then
  log "Worker MemAvailable=${WORKER_AVAIL_GIB} GiB < ${MIN_MEM_GIB} GiB; dropping page cache on ${WORKER_HOST}..."
  ssh_worker "sudo -n /usr/bin/tee /proc/sys/vm/drop_caches <<< 3 >/dev/null 2>&1 || true"
  WORKER_AVAIL_GIB="$(ssh_worker "awk '/MemAvailable/ {printf \"%d\", \$2/1024/1024}' /proc/meminfo")"
fi
log "MemAvailable: rank0=${RANK0_AVAIL_GIB} GiB, worker=${WORKER_AVAIL_GIB} GiB"
(( RANK0_AVAIL_GIB >= MIN_MEM_GIB )) || die "Rank 0 MemAvailable=${RANK0_AVAIL_GIB} GiB < ${MIN_MEM_GIB} GiB"
(( WORKER_AVAIL_GIB >= MIN_MEM_GIB )) || die "Worker MemAvailable=${WORKER_AVAIL_GIB} GiB < ${MIN_MEM_GIB} GiB"

log "Starting Rank 0 (${RANK0_IP})..."
"${RANK0_CMD[@]}" >/dev/null

log "Starting Rank 1 on worker (${WORKER_HOST})..."
RANK1_QUOTED="$(printf '%q ' "${RANK1_CMD[@]}")"
ssh_worker "$RANK1_QUOTED >/dev/null"

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
HEALTH_URL="http://${API_HOST}:${PORT}/health"

log "Waiting for TP=2 health endpoint ${HEALTH_URL} (timeout ${WAIT_TIMEOUT}s)..."
deadline=$((SECONDS + WAIT_TIMEOUT))
while (( SECONDS < deadline )); do
  if ! docker ps --format '{{.Names}}' | grep -qx "$TP2_CONTAINER_NAME"; then
    docker logs --tail 80 "$TP2_CONTAINER_NAME" >&2 || true
    ssh_worker "docker logs --tail 80 '$TP2_CONTAINER_NAME'" >&2 || true
    die "Rank 0 container $TP2_CONTAINER_NAME exited unexpectedly"
  fi
  if ! ssh_worker "docker ps --format '{{.Names}}' | grep -qx '$TP2_CONTAINER_NAME'"; then
    docker logs --tail 80 "$TP2_CONTAINER_NAME" >&2 || true
    ssh_worker "docker logs --tail 80 '$TP2_CONTAINER_NAME'" >&2 || true
    die "Rank 1 container $TP2_CONTAINER_NAME on ${WORKER_HOST} exited unexpectedly"
  fi
  if curl -sf -m 3 -o /dev/null "$HEALTH_URL"; then
    log "TP=2 service healthy at ${HEALTH_URL}"
    exit 0
  fi
  sleep 2
done

docker logs --tail 80 "$TP2_CONTAINER_NAME" >&2 || true
ssh_worker "docker logs --tail 80 '$TP2_CONTAINER_NAME'" >&2 || true
die "Timed out after ${WAIT_TIMEOUT}s waiting for TP=2 health"
