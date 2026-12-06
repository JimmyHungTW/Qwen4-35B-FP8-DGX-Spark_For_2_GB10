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

ACTION="${1:-start}"
DRY_RUN="${DRY_RUN:-0}"

IMAGE="${TP2_IMAGE:-tensorfold:source-roce}"
CONTAINER_NAME="${TP2_CONTAINER_NAME:-qwen4-35b-a3b-fp8-tp2}"
MODEL_NAME="${TP2_MODEL_NAME:-Cyber-Frost-35B-FP8}"

GB10_IP="${GB10_IP:-192.168.100.10}"
GX10_HOST="${GX10_HOST:-192.168.100.11}"
GX10_SSH_USER="${GX10_SSH_USER:-$(id -un)}"
MASTER_PORT="${TP2_MASTER_PORT:-29551}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CONTEXT="${CONTEXT:-1048576}"
PARALLEL="${PARALLEL:-8}"
KV_DTYPE="${KV_DTYPE:-fp8}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
MEMORY_RESERVE_GIB="${TP2_MEMORY_RESERVE_GIB:-${MEMORY_RESERVE_GIB:-2}}"

TP2_SHARD_HEAD="${TP2_SHARD_HEAD:-1}"
TP2_DECODE_GRAPH="${TP2_DECODE_GRAPH:-1}"
TP2_WINDOW_GRAPH="${TP2_WINDOW_GRAPH:-1}"
AUTO_STOP_CONFLICTS="${AUTO_STOP_CONFLICTS:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-300}"
MIN_MEM_GIB="${TP2_MIN_MEM_GIB:-45}"

STATE_DIR="$SCRIPT_DIR/.state"
SHA_FILE="${TP2_SHA_FILE:-$STATE_DIR/checkpoint-cyber-fp8.sha256}"
GB10_RANK_KEY="${TP2_GB10_RANK_KEY:-$STATE_DIR/rank.key}"
GX10_RANK_KEY="${TP2_GX10_RANK_KEY:-/home/${GX10_SSH_USER}/.state/qwen4-cyber-tp2-rank.key}"
GB10_MODEL_DIR="${TP2_GB10_MODEL_DIR:-$HOME/models/glm53-exl3-hf-cache/qwen4-cyber-tp2/Cyber-Frost-35B-FP8}"
GX10_PLE_DIR="${TP2_GX10_PLE_DIR:-/home/${GX10_SSH_USER}/models/qwen4-cyber-tp2-ple}"
GX10_NFS_VOL="${TP2_GX10_NFS_VOL:-qwen4-cyber-tp2-nfs}"

ssh_gx10() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "${GX10_SSH_USER}@${GX10_HOST}" "$@"
}

if [[ ! -s "$SHA_FILE" ]]; then
  echo "ERROR: Missing checkpoint sha256 file: $SHA_FILE" >&2
  exit 1
fi
CHECKPOINT_SHA256="$(tr -d '[:space:]' < "$SHA_FILE")"
if [[ ! "$CHECKPOINT_SHA256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "ERROR: Invalid 64-hex checkpoint sha256 in $SHA_FILE: '$CHECKPOINT_SHA256'" >&2
  exit 1
fi

if [[ ! -s "$GB10_RANK_KEY" ]]; then
  echo "ERROR: Missing rank secret key on gb10: $GB10_RANK_KEY" >&2
  exit 1
fi

if [[ ! -d "$GB10_MODEL_DIR" ]]; then
  echo "ERROR: Missing gb10 model export dir: $GB10_MODEL_DIR" >&2
  exit 1
fi

# Verify image parity and gx10 prerequisites
GB10_IMG_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE" 2>/dev/null || true)"
GX10_IMG_ID="$(ssh_gx10 "docker image inspect --format '{{.Id}}' '$IMAGE' 2>/dev/null || true")"
if [[ -z "$GB10_IMG_ID" || -z "$GX10_IMG_ID" ]]; then
  echo "ERROR: Image '$IMAGE' missing (gb10='$GB10_IMG_ID', gx10='$GX10_IMG_ID')" >&2
  exit 1
fi
if [[ "$GB10_IMG_ID" != "$GX10_IMG_ID" ]]; then
  echo "ERROR: Image ID mismatch between gb10 ($GB10_IMG_ID) and gx10 ($GX10_IMG_ID)" >&2
  exit 1
fi

GB10_KEY_SHA="$(sha256sum "$GB10_RANK_KEY" | awk '{print $1}')"
GX10_KEY_SHA="$(ssh_gx10 "test -s '$GX10_RANK_KEY' && sha256sum '$GX10_RANK_KEY' | awk '{print \$1}'" || true)"
if [[ -z "$GX10_KEY_SHA" || "$GB10_KEY_SHA" != "$GX10_KEY_SHA" ]]; then
  echo "ERROR: Rank secret key missing or mismatched between gb10 and gx10" >&2
  exit 1
fi

ssh_gx10 "docker volume inspect '$GX10_NFS_VOL' >/dev/null 2>&1" || {
  echo "ERROR: Docker NFS volume '$GX10_NFS_VOL' missing on gx10" >&2
  exit 1
}
for n in $(seq -w 1 11); do
  ssh_gx10 "test -f '$GX10_PLE_DIR/model-000${n}-of-00033.safetensors'" || {
    echo "ERROR: Missing local PLE shard on gx10: $GX10_PLE_DIR/model-000${n}-of-00033.safetensors" >&2
    exit 1
  }
done

COMMON_ENV_ARGS=(
  -e "NCCL_IB_DISABLE=0"
  -e "NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1"
  -e "NCCL_IB_GID_INDEX=3"
  -e "NCCL_SOCKET_IFNAME=enp1s0f1np1"
  -e "NCCL_CROSS_NIC=0"
  -e "NCCL_P2P_DISABLE=1"
  -e "NCCL_SHM_DISABLE=1"
  -e "NCCL_MIN_NCHANNELS=${TP2_NCCL_CHANNELS:-4}"
  -e "NCCL_MAX_NCHANNELS=${TP2_NCCL_CHANNELS:-4}"
  -e "TENSORFOLD_MEMORY_RESERVE_GIB=${MEMORY_RESERVE_GIB}"
  -e "TENSORFOLD_CHECKPOINT_SHA256=${CHECKPOINT_SHA256}"
  -e "TENSORFOLD_PREFILL_SHARE=${PREFILL_SHARE:-0.68}"
  -e "TENSORFOLD_LIBTURBOJPEG=/lib/aarch64-linux-gnu/libturbojpeg.so.0"
  -e "TENSORFOLD_LIBWEBP=/lib/aarch64-linux-gnu/libwebpdecoder.so.3"
  -e "TF_RANK_SECRET_FILE=/run/secrets/rank.key"
  -e "TF_FLASHNEXT_KV_PAGES=${KV_PAGES:-256}"
  -e "TF_FLASHNEXT_KV_PAGES_ALL=${KV_PAGES_ALL:-0}"
  -e "TF_FLASHNEXT_FUSED_SPLIT=${FUSED_SPLIT:-1}"
  -e "TF_FLASHNEXT_DENSE_FP8=${DENSE_FP8:-1}"
  -e "TF_FLASHNEXT_MOE_DECODE_FP8=${MOE_DECODE_FP8:-1}"
  -e "TF_FLASHNEXT_DRAFTS=${MTP_DRAFTS:-6}"
  -e "TF_FLASHNEXT_DRAFTS_GREEDY=${MTP_DRAFTS_GREEDY:-8}"
  -e "TF_FLASHNEXT_DECODE_GRAPH=${TP2_DECODE_GRAPH}"
  -e "TF_FLASHNEXT_SHARD_HEAD=${TP2_SHARD_HEAD}"
  -e "TF_FLASHNEXT_TP_WINDOW_GRAPH=${TP2_WINDOW_GRAPH}"
  -e "TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1"
  -e "TF_FLASHNEXT_PREFILL_MTP_LEAN=1"
  -e "TF_FLASHNEXT_GDN_CHAIN_TPR=0"
  -e "TF_FLASHNEXT_ATTN_LANES=1"
  -e "TF_FLASHNEXT_POOLED_FP8=${POOLED_FP8:-1}"
  -e "TF_FLASHNEXT_CONFIDENCE=-0.35"
  -e "TF_FLASHNEXT_GATHER_EARLY=1"
  -e "TF_FLASHNEXT_HEAD_FP8=${HEAD_FP8:-1}"
  -e "TF_QMMF_HALF_BN=${QMMF_HALF_BN:-1}"
  -e "TF_FLASHNEXT_CHUNK=${CHUNK:-4352}"
  -e "TF_FLASHNEXT_GRAPH_TAIL=1"
  -e "TF_FLASHNEXT_WARM_AHEAD=1"
  -e "TF_FLASHNEXT_TABLE_WARM=${TP2_TABLE_WARM:-1}"
  -e "TF_FLASHNEXT_PLE_IO=${TP2_PLE_IO:-mmap}"
  -e "TF_FLASHNEXT_HC_FP8=${HC_FP8:-1}"
)
if [[ -n "${TP2_NCCL_PROTO:-}" ]]; then
  COMMON_ENV_ARGS+=(-e "NCCL_PROTO=${TP2_NCCL_PROTO}")
fi
if [[ -n "${NCCL_DEBUG:-}" ]]; then
  COMMON_ENV_ARGS+=(-e "NCCL_DEBUG=${NCCL_DEBUG}")
fi
if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  COMMON_ENV_ARGS+=(-e "TENSORFOLD_API_KEY=${TENSORFOLD_API_KEY}")
fi

COMMON_DOCKER_FLAGS=(
  -d
  --name "$CONTAINER_NAME"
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
  --name "$MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --context "$CONTEXT"
  --kv-cache "$KV_DTYPE"
  --parallel "$PARALLEL"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --backend cuda
  --thinking
  --tp 2
  --master "$GB10_IP"
  --master-port "$MASTER_PORT"
  --rank-secret /run/secrets/rank.key
)
if [[ "$VISION" == "1" ]]; then
  COMMON_SERVE_ARGS+=(--vision --vision-max-images "$VISION_MAX_IMAGES")
fi

RANK0_CMD=(
  docker run
  "${COMMON_DOCKER_FLAGS[@]}"
  "${COMMON_ENV_ARGS[@]}"
  -v "${GB10_MODEL_DIR}:/model:ro"
  -v "${GB10_RANK_KEY}:/run/secrets/rank.key:ro"
  "$IMAGE"
  "${COMMON_SERVE_ARGS[@]}"
  --rank 0
)

GX10_VOL_ARGS=(
  -v "${GX10_NFS_VOL}:/model:ro"
  -v "${GX10_RANK_KEY}:/run/secrets/rank.key:ro"
)
for n in $(seq -w 1 11); do
  GX10_VOL_ARGS+=(-v "${GX10_PLE_DIR}/model-000${n}-of-00033.safetensors:/model/model-000${n}-of-00033.safetensors:ro")
done

RANK1_CMD=(
  docker run
  "${COMMON_DOCKER_FLAGS[@]}"
  "${COMMON_ENV_ARGS[@]}"
  "${GX10_VOL_ARGS[@]}"
  "$IMAGE"
  "${COMMON_SERVE_ARGS[@]}"
  --rank 1
)

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY_RUN=1 preflight OK:"
  echo "  IMAGE=$IMAGE ($GB10_IMG_ID)"
  echo "  CHECKPOINT_SHA256=$CHECKPOINT_SHA256"
  echo "  ACTION=$ACTION"
  printf '  RANK0(gb10):'; printf ' %q' "${RANK0_CMD[@]}"; echo
  printf '  RANK1(gx10):'; printf ' %q' "${RANK1_CMD[@]}"; echo
  exit 0
fi

if [[ "$ACTION" == "restart" ]]; then
  echo "Restarting ${CONTAINER_NAME} on gb10 and gx10..."
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  ssh_gx10 "docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1 || true"
fi

if [[ "$AUTO_STOP_CONFLICTS" == "1" ]]; then
  if docker ps -a --format '{{.Names}}' | grep -qx "qwen4-35b-a3b-fp8"; then
    echo "Stopping conflicting single-GPU container qwen4-35b-a3b-fp8 on gb10..."
    docker rm -f qwen4-35b-a3b-fp8 >/dev/null 2>&1 || true
  fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  ssh_gx10 "docker rm -f '$CONTAINER_NAME' inkling2-mini-tf >/dev/null 2>&1 || true"
fi

GB10_AVAIL_GIB="$(awk '/MemAvailable/ {printf "%d", $2/1024/1024}' /proc/meminfo)"
GX10_AVAIL_GIB="$(ssh_gx10 "awk '/MemAvailable/ {printf \"%d\", \$2/1024/1024}' /proc/meminfo")"
if (( GX10_AVAIL_GIB < MIN_MEM_GIB )); then
  echo "gx10 MemAvailable=${GX10_AVAIL_GIB} GiB < ${MIN_MEM_GIB} GiB; dropping page cache on gx10..."
  ssh_gx10 "sudo -n /usr/bin/tee /proc/sys/vm/drop_caches <<< 3 >/dev/null 2>&1 || true"
  GX10_AVAIL_GIB="$(ssh_gx10 "awk '/MemAvailable/ {printf \"%d\", \$2/1024/1024}' /proc/meminfo")"
fi
echo "MemAvailable: gb10=${GB10_AVAIL_GIB} GiB, gx10=${GX10_AVAIL_GIB} GiB"
if (( GB10_AVAIL_GIB < MIN_MEM_GIB )); then
  echo "ERROR: gb10 MemAvailable=${GB10_AVAIL_GIB} GiB < ${MIN_MEM_GIB} GiB" >&2
  exit 1
fi
if (( GX10_AVAIL_GIB < MIN_MEM_GIB )); then
  echo "ERROR: gx10 MemAvailable=${GX10_AVAIL_GIB} GiB < ${MIN_MEM_GIB} GiB" >&2
  exit 1
fi

echo "Starting Rank 0 on gb10 (${GB10_IP})..."
"${RANK0_CMD[@]}" >/dev/null

echo "Starting Rank 1 on gx10 (${GX10_HOST})..."
RANK1_QUOTED="$(printf '%q ' "${RANK1_CMD[@]}")"
ssh_gx10 "$RANK1_QUOTED >/dev/null"

echo "Waiting for TP=2 health endpoint http://127.0.0.1:${PORT}/health (timeout ${WAIT_TIMEOUT}s)..."
deadline=$((SECONDS + WAIT_TIMEOUT))
while (( SECONDS < deadline )); do
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "ERROR: Rank 0 container $CONTAINER_NAME on gb10 exited early!" >&2
    echo "=== gb10 logs ===" >&2
    docker logs --tail 80 "$CONTAINER_NAME" >&2 || true
    echo "=== gx10 logs ===" >&2
    ssh_gx10 "docker logs --tail 80 '$CONTAINER_NAME'" >&2 || true
    exit 1
  fi
  if ! ssh_gx10 "docker ps --format '{{.Names}}' | grep -qx '$CONTAINER_NAME'"; then
    echo "ERROR: Rank 1 container $CONTAINER_NAME on gx10 exited early!" >&2
    echo "=== gb10 logs ===" >&2
    docker logs --tail 80 "$CONTAINER_NAME" >&2 || true
    echo "=== gx10 logs ===" >&2
    ssh_gx10 "docker logs --tail 80 '$CONTAINER_NAME'" >&2 || true
    exit 1
  fi
  if curl -sf -m 3 -o /dev/null "http://127.0.0.1:${PORT}/health"; then
    echo "TP=2 service is healthy at http://127.0.0.1:${PORT}/health"
    exit 0
  fi
  sleep 2
done

echo "ERROR: Timed out after ${WAIT_TIMEOUT}s waiting for TP=2 health" >&2
echo "=== gb10 logs ===" >&2
docker logs --tail 80 "$CONTAINER_NAME" >&2 || true
echo "=== gx10 logs ===" >&2
ssh_gx10 "docker logs --tail 80 '$CONTAINER_NAME'" >&2 || true
exit 1
