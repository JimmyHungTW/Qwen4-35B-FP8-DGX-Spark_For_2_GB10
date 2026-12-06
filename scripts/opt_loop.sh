#!/usr/bin/env bash
# Run sequential unattended optimization rounds with agy, chaining handoff_v<N-1>.md -> handoff_v<N>.md.
# After every CODEX_EVERY (default: 3) rounds, runs a multi-turn back-and-forth consultation
# between agy and Codex CLI (default model: gpt-6.2-astra) and feeds the resulting ideas into the next round.
#
# Usage:
#   ./scripts/opt_loop.sh                          # 10 rounds starting from next handoff (v6..v15)
#   EFFORT=high ./scripts/opt_loop.sh
#   CODEX_MODEL="gpt-6.2-astra" CODEX_EVERY=3 CODEX_TURNS=3 ./scripts/opt_loop.sh
#   tmux new -s opt-loop 'EFFORT=high ./scripts/opt_loop.sh'
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."
mkdir -p logs docs

STOP_FILE="${STOP_FILE:-logs/.opt_stop}"
check_stop() {
  if [[ -f "$STOP_FILE" ]]; then
    echo "[$(date '+%F %T')] Stop requested via ${STOP_FILE}; exiting gracefully."
    rm -f "$STOP_FILE"
    exit 0
  fi
}

# Default START_ROUND to (highest existing handoff_v*.md number + 1)
if [[ -z "${START_ROUND:-}" ]]; then
  latest_num=0
  for f in handoff_v*.md; do
    [[ -f "$f" ]] || continue
    n="${f#handoff_v}"
    n="${n%.md}"
    if [[ "$n" =~ ^[0-9]+$ ]] && (( n > latest_num )); then
      latest_num=$n
    fi
  done
  START_ROUND=$((latest_num + 1))
fi

NUM_ROUNDS="${NUM_ROUNDS:-10}"
END_ROUND=$((START_ROUND + NUM_ROUNDS - 1))
PRINT_TIMEOUT="${PRINT_TIMEOUT:-0s}"
MODEL="${MODEL:-}"
EFFORT="${EFFORT:-}"

CODEX_EVERY="${CODEX_EVERY:-3}"
CODEX_MODEL="${CODEX_MODEL:-gpt-6.2-astra}"
CODEX_TURNS="${CODEX_TURNS:-3}"

if (( CODEX_EVERY > 0 )) && ! command -v codex >/dev/null 2>&1; then
  echo "WARN: 'codex' CLI not found in PATH. Install Codex CLI (or add it to PATH) before round ${CODEX_EVERY}, or set CODEX_EVERY=0 to disable." >&2
fi

AGY_FLAGS=(
  --dangerously-skip-permissions
  --print-timeout "$PRINT_TIMEOUT"
)
[[ -n "$MODEL" ]]  && AGY_FLAGS+=(--model "$MODEL")
[[ -n "$EFFORT" ]] && AGY_FLAGS+=(--effort "$EFFORT")

PENDING_CONSULT=""

for (( idx=1; idx<=NUM_ROUNDS; idx++ )); do
  check_stop
  r=$((START_ROUND + idx - 1))
  PREV_HANDOFF="handoff_v$((r - 1)).md"
  if [[ ! -f "$PREV_HANDOFF" ]]; then
    PREV_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
  fi
  if [[ -z "$PREV_HANDOFF" || ! -f "$PREV_HANDOFF" ]]; then
    echo "ERROR: No previous handoff_v*.md found to start round ${r}." >&2
    exit 1
  fi

  NEXT_HANDOFF="handoff_v${r}.md"
  REPORT="docs/neon_${r}.md"
  LOG="logs/opt_round_${r}.log"

  CONSULT_NOTE=""
  if [[ -n "$PENDING_CONSULT" && -f "$PENDING_CONSULT" ]]; then
    CONSULT_NOTE="Also read ${PENDING_CONSULT} (ideas from the recent Codex CLI brainstorm) and prioritize the strongest verified ideas from it alongside your own findings."
  fi

  echo "============================================================"
  echo "[$(date '+%F %T')] Starting Round ${idx}/${NUM_ROUNDS} (v${r})"
  echo "  Input handoff : ${PREV_HANDOFF}"
  [[ -n "$PENDING_CONSULT" ]] && echo "  Codex notes   : ${PENDING_CONSULT}"
  echo "  Report output : ${REPORT}"
  echo "  Next handoff  : ${NEXT_HANDOFF}"
  echo "  Log file      : ${LOG}"
  echo "============================================================"

  PROMPT=$(cat <<EOF
Read ${PREV_HANDOFF}, then, your objective is to find and implement ways to improve the model's **decode tokens/sec and prefill tokens/sec**, specifically in TP4 !
${CONSULT_NOTE}

Your goal is to find and implement ways to improve **decode tokens/sec and prefill tokens/sec** on this repo.

Explore the repository autonomously. Understand the existing implementation, architecture, optimizations, hardware assumptions, and relevant upstream dependencies, then identify the highest-potential opportunities for further performance improvement.

Do not constrain yourself to any predetermined optimization strategy or specific files. Look across the entire inference stack and make whatever code changes appear most promising.

You may investigate and analyze areas such as CUDA kernels, memory movement, quantization, MoE execution, attention, speculative decoding, tensor parallelism, communication, CUDA graphs, scheduling, synchronization, batching, kernel launches, CPU overhead, or algorithmic design—but treat these only as examples, not a checklist.

Also inspect relevant upstream projects such as vLLM, FlashInfer, ExLlamaV3, and related CUDA implementations when useful, and adapt applicable ideas if they can improve this repository.

Prioritize improvements to:

* decode tok/s
* realistic prose/code decode tok/s
* long-context decode tok/s
* prefill tok/s
* throughput at useful concurrency levels

Preserve correctness, model quality, stability, supported context length, and practical KV-cache capacity.

Do not assume existing design decisions are optimal.

Write your report in ${REPORT}

Then, start working towards that plan unattended. This all needs to happen fast.

After the job is complete end to end, write the recent speed/decode improvements in ${NEXT_HANDOFF}, what worked, what didnt.
EOF
)

  set +e
  agy -p "$PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e

  echo "[$(date '+%F %T')] Finished Round ${idx}/${NUM_ROUNDS} (v${r}, exit code: ${rc})."
  if (( rc != 0 )); then
    echo "[$(date '+%F %T')] Round v${r} exited non-zero (${rc}); stopping loop." >&2
    exit "$rc"
  fi

  check_stop

  PENDING_CONSULT=""

  # After every CODEX_EVERY rounds (except after the final round), consult Codex CLI back-and-forth
  if (( CODEX_EVERY > 0 && idx % CODEX_EVERY == 0 && idx < NUM_ROUNDS )); then
    LATEST_HANDOFF="$NEXT_HANDOFF"
    [[ -f "$LATEST_HANDOFF" ]] || LATEST_HANDOFF="$(ls -1v handoff_v*.md | tail -n 1)"
    CONSULT_OUT="docs/codex_consult_v${r}.md"
    CONSULT_LOG="logs/codex_consult_v${r}.log"

    echo "============================================================"
    echo "[$(date '+%F %T')] Running Codex CLI consultation after round ${idx} (v${r})"
    echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns)"
    echo "  Input handoff : ${LATEST_HANDOFF}"
    echo "  Output notes  : ${CONSULT_OUT}"
    echo "============================================================"

    CONSULT_PROMPT=$(cat <<EOF
You are doing a deep technical brainstorming & critique session with Codex CLI (model: ${CODEX_MODEL}) after completing optimization round v${r}.

Read ${LATEST_HANDOFF} and ${REPORT} first so you know every optimization already tried, current bottlenecks, and what failed.

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with Codex CLI using \`codex exec -m ${CODEX_MODEL}\` (run \`codex exec --help\` first if needed to verify exact flags; use \`codex exec resume --last\` or pass prior context for follow-up turns):
- **Turn 1:** Send Codex a concise technical summary of the architecture, current benchmark numbers, bottlenecks, and failed attempts from ${LATEST_HANDOFF}, and ask for 5-8 concrete, non-obvious CUDA / Zig / attention / MoE / MTP / TP4 / scheduling optimization ideas.
- **Turns 2..${CODEX_TURNS}:** Inspect the actual files in this repo to fact-check Codex's suggestions (register/SMEM limits, data layouts, TP4 constraints, hardware limits), push back on anything infeasible or already done, share specific code snippets or constraints back with Codex, and iterate until you converge on the sharpest, highest-ROI implementation ideas.

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked recommendations (with exact file paths, technical rationale, risks, and expected decode/prefill/TP4 impact) into ${CONSULT_OUT}.
EOF
)

    set +e
    agy -p "$CONSULT_PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$CONSULT_LOG"
    crc=${PIPESTATUS[0]}
    set -e

    if (( crc == 0 )) && [[ -f "$CONSULT_OUT" ]]; then
      PENDING_CONSULT="$CONSULT_OUT"
      echo "[$(date '+%F %T')] Codex consultation saved to ${CONSULT_OUT}; will feed into round v$((r + 1))."
    else
      echo "[$(date '+%F %T')] WARN: Codex consultation failed (exit ${crc}); continuing to next round without it." >&2
    fi
  fi
done

echo "[$(date '+%F %T')] All ${NUM_ROUNDS} rounds (${START_ROUND}..${END_ROUND}) complete."
