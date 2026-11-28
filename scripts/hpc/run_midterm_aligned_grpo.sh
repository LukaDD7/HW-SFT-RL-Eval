#!/usr/bin/env bash
set -euo pipefail

HW_EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
DUAL_ROOT="${DUAL_ROOT:-/inspire/hdd/global_user/mengweicheng-240108120092/lzy/projects/Dual-Track-OPD}"
TRAIN_PYTHON="${TRAIN_PYTHON:-/inspire/hdd/global_user/mengweicheng-240108120092/lzy/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python}"
STORAGE_ROOT="${STORAGE_ROOT:-/inspire/hdd/global_user/mengweicheng-240108120092/lzy/fc-opd-storage/outputs/midterm-matched-grpo-20261125}"
RUN_ROOT="${RUN_ROOT:-${STORAGE_ROOT}/own-runs}"
HF_HOME="${HF_HOME:-${STORAGE_ROOT}/assets/hf-cache}"
RUNNER="$DUAL_ROOT/scripts/sft_rl/run_midterm.py"
DATA_CONFIG="$DUAL_ROOT/configs/data/midterm_rl_aligned_v2.yaml"
T1_CONFIG="$DUAL_ROOT/configs/experiment/midterm_t1_base_grpo_aligned_v2.yaml"
T5_CONFIG="$DUAL_ROOT/configs/experiment/midterm_t5_base_sft_grpo_aligned_v2.yaml"
REWARD_AUDIT="$STORAGE_ROOT/setup/aligned-reward-replay-v2.json"
PREPARED_ROOT="$STORAGE_ROOT/assets/own-aligned-v2"

usage() {
  cat <<'EOF'
Run from the HWEval repository root; all paths and environment setup are built in.
Without --execute the command prepares/checks data and prints the stage command.
Only one 8-GPU stage may run at a time.

  bash scripts/hpc/run_midterm_aligned_grpo.sh T1 smoke --execute
  bash scripts/hpc/run_midterm_aligned_grpo.sh T1 approve-smoke --reviewer NAME --confirm-semantic-smoke
  bash scripts/hpc/run_midterm_aligned_grpo.sh T1 cleanup-smoke --execute
  bash scripts/hpc/run_midterm_aligned_grpo.sh T1 full --execute
  # Only after interruption: resume requires a complete checkpoint; restart requires none.
  bash scripts/hpc/run_midterm_aligned_grpo.sh T1 full --execute --resume
  bash scripts/hpc/run_midterm_aligned_grpo.sh T1 restart --execute

  bash scripts/hpc/run_midterm_aligned_grpo.sh T5 sft-smoke --execute
  bash scripts/hpc/run_midterm_aligned_grpo.sh T5 approve-sft-smoke --reviewer NAME --confirm-semantic-smoke
  bash scripts/hpc/run_midterm_aligned_grpo.sh T5 sft-full --execute
  bash scripts/hpc/run_midterm_aligned_grpo.sh T5 smoke --execute
  bash scripts/hpc/run_midterm_aligned_grpo.sh T5 approve-smoke --reviewer NAME --confirm-semantic-smoke
  bash scripts/hpc/run_midterm_aligned_grpo.sh T5 cleanup-smoke --execute
  bash scripts/hpc/run_midterm_aligned_grpo.sh T5 full --execute

This is our Dual-Track-OPD/veRL runtime with our aligned v2 reward and exact-exclusion
Geometry3K monitor. It does not require the original collector, hybrid runtime,
OSS v3 reward, or original validation assets. A full run requires the corresponding
verified, human-reviewed smoke. T5 full uses only its new final step-6939 SFT parent.
Execute launches a detached supervisor with persistent PID/log/exit-status records and returns.
Full GRPO saves every 25 steps, validates every 50, and keeps one regular plus protected best.
Resume/restart never overwrites old attempts.
cleanup-smoke irreversibly deletes only smoke weights after every task stage is reviewed;
logs and audit receipts are retained and verified by full. T5 cleanup requires both
SFT and GRPO smoke reviews, so do not use it before SFT full.
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 2
}

TASK="${1:-}"
ACTION="${2:-}"
if [[ "$TASK" == "-h" || "$TASK" == "--help" ]]; then
  usage
  exit 0
fi
[[ -n "$TASK" && -n "$ACTION" ]] || { usage; exit 2; }
shift 2
EXECUTE=0
REVIEWER=""
CONFIRM=0
CLEANUP=0
RESUME=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --reviewer)
      [[ $# -ge 2 ]] || die "--reviewer needs a value"
      REVIEWER="$2"
      shift 2
      ;;
    --confirm-semantic-smoke) CONFIRM=1; shift ;;
    --resume) RESUME=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done
[[ "$TASK" == "T1" || "$TASK" == "T5" ]] || die "Task must be T1 or T5"

RESTART=0
case "$TASK:$ACTION" in
  T1:smoke|T1:full) CONFIG="$T1_CONFIG"; STAGE=grpo; MODE="$ACTION"; REVIEW=0 ;;
  T1:restart) CONFIG="$T1_CONFIG"; STAGE=grpo; MODE=full; REVIEW=0; RESTART=1 ;;
  T1:approve-smoke) CONFIG="$T1_CONFIG"; STAGE=grpo; MODE=smoke; REVIEW=1 ;;
  T1:cleanup-smoke) CONFIG="$T1_CONFIG"; STAGE=grpo; MODE=smoke; REVIEW=0; CLEANUP=1 ;;
  T5:sft-smoke) CONFIG="$T5_CONFIG"; STAGE=sft; MODE=smoke; REVIEW=0 ;;
  T5:sft-full) CONFIG="$T5_CONFIG"; STAGE=sft; MODE=full; REVIEW=0 ;;
  T5:smoke|T5:full) CONFIG="$T5_CONFIG"; STAGE=grpo; MODE="$ACTION"; REVIEW=0 ;;
  T5:restart) CONFIG="$T5_CONFIG"; STAGE=grpo; MODE=full; REVIEW=0; RESTART=1 ;;
  T5:approve-smoke) CONFIG="$T5_CONFIG"; STAGE=grpo; MODE=smoke; REVIEW=1 ;;
  T5:approve-sft-smoke) CONFIG="$T5_CONFIG"; STAGE=sft; MODE=smoke; REVIEW=1 ;;
  T5:cleanup-smoke) CONFIG="$T5_CONFIG"; STAGE=grpo; MODE=smoke; REVIEW=0; CLEANUP=1 ;;
  *) die "Unsupported $TASK action: $ACTION; use --help" ;;
esac
if [[ "$RESUME" == "1" ]]; then
  [[ "$STAGE" == "grpo" && "$MODE" == "full" && "$RESTART" == "0" ]] || \
    die "--resume is only valid for a full GRPO action, not smoke, SFT, or restart"
fi
if [[ "$TASK" == "T1" ]]; then
  FILTER_MIN_ROWS=25600
  FILTER_RECEIPT="$STORAGE_ROOT/setup/t1-rl-filter.json"
else
  FILTER_MIN_ROWS=14848
  FILTER_RECEIPT="$STORAGE_ROOT/setup/t5-rl-filter.json"
fi
if [[ "$CLEANUP" == "1" ]]; then
  [[ "$EXECUTE" == "1" ]] || die "cleanup-smoke permanently deletes reviewed smoke weights; pass --execute to confirm"
fi
if [[ "$REVIEW" == "1" ]]; then
  [[ "$EXECUTE" == "0" ]] || die "Review actions never accept --execute"
  [[ -n "$REVIEWER" && "$REVIEWER" != "NAME" && "$REVIEWER" != "实际复核人" ]] || die "Supply the actual --reviewer NAME"
  [[ "$CONFIRM" == "1" ]] || die "Inspect the actual smoke, then pass --confirm-semantic-smoke"
else
  [[ -z "$REVIEWER" && "$CONFIRM" == "0" ]] || die "Review flags are only valid for approve-smoke actions"
fi

[[ -f "$TRAIN_PYTHON" && -x "$TRAIN_PYTHON" ]] || die "Own training Python is not executable: $TRAIN_PYTHON"
[[ -f "$RUNNER" && -f "$CONFIG" && -f "$DATA_CONFIG" ]] || die "Own runtime/config not found under $DUAL_ROOT"
RUN_ROOT="$(realpath -m -- "$RUN_ROOT")"
HF_HOME="$(realpath -m -- "$HF_HOME")"
for path in "$RUN_ROOT" "$HF_HOME"; do
  case "$path" in
    "$HW_EVAL_ROOT"|"$HW_EVAL_ROOT"/*|"$DUAL_ROOT"|"$DUAL_ROOT"/*) die "Runtime paths must be outside both Git repositories: $path" ;;
  esac
done
mkdir -p "$RUN_ROOT" "$HF_HOME" "$(dirname "$REWARD_AUDIT")"
export PYTHONPATH="$DUAL_ROOT/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
exec {LOCK_FD}>"$RUN_ROOT/launch.lock"
flock -n "$LOCK_FD" || die "Another aligned T1/T5 action is running; use one 8-GPU stage at a time"

if [[ "$REVIEW" == "1" ]]; then
  exec "$TRAIN_PYTHON" "$RUNNER" review-smoke --config "$CONFIG" --stage "$STAGE" \
    --reviewer "$REVIEWER" --confirm-semantic-smoke
fi
if [[ "$CLEANUP" == "1" ]]; then
  exec "$TRAIN_PYTHON" "$RUNNER" cleanup-smoke --config "$CONFIG"
fi

if [[ ! -f "$PREPARED_ROOT/T1/receipt.json" || ! -f "$PREPARED_ROOT/T5/receipt.json" || ! -f "$PREPARED_ROOT/validation_receipt.json" ]] || { [[ "$TASK" == "T5" ]] && [[ ! -f "$RUN_ROOT/T5/preparation/sft_inventory.json" ]]; }; then
  "$TRAIN_PYTHON" "$RUNNER" prepare --config "$CONFIG"
else
  echo "REUSE_PINNED_ALIGNED_DATA=$PREPARED_ROOT"
fi
if [[ ! -f "$REWARD_AUDIT" ]]; then
  "$TRAIN_PYTHON" "$DUAL_ROOT/scripts/sft_rl/audit_aligned_rewards.py" \
    --config "$DATA_CONFIG" --output "$REWARD_AUDIT"
else
  "$TRAIN_PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r.get("status")=="PASS", r; print("REUSE_REWARD_REPLAY=PASS")' "$REWARD_AUDIT"
fi
"$TRAIN_PYTHON" "$RUNNER" inspect --config "$CONFIG" --stage grpo --max-rows 4
"$TRAIN_PYTHON" "$RUNNER" inspect --config "$CONFIG" --stage grpo --split validation --max-rows 4
if [[ "$STAGE" == "grpo" ]]; then
  "$TRAIN_PYTHON" "$RUNNER" inspect --config "$CONFIG" --stage grpo --split train \
    --max-rows -1 --filter-overlong-prompts --require-min-rows "$FILTER_MIN_ROWS" \
    --output "$FILTER_RECEIPT" --reuse-output
fi
if [[ "$TASK" == "T5" && "$STAGE" == "sft" ]]; then
  "$TRAIN_PYTHON" "$RUNNER" inspect --config "$CONFIG" --stage sft --max-rows 2
fi
ARGS=(run --config "$CONFIG" --stage "$STAGE" --mode "$MODE")
if [[ "$TASK" == "T5" && "$STAGE" == "grpo" ]]; then
  PARENT_STEP=6939
  [[ "$MODE" == "smoke" ]] && PARENT_STEP=1
  ARGS+=(--sft-checkpoint "$RUN_ROOT/T5/sft_$MODE/global_step_$PARENT_STEP/huggingface")
fi
[[ "$RESUME" == "1" ]] && ARGS+=(--resume)
[[ "$RESTART" == "1" ]] && ARGS+=(--restart)
if [[ "$EXECUTE" == "0" ]]; then
  exec "$TRAIN_PYTHON" "$RUNNER" "${ARGS[@]}"
fi
ARGS+=(--execute)
LAUNCH_ID="${TASK}_${STAGE}_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
SUPERVISOR_DIR="$RUN_ROOT/$TASK/background/$LAUNCH_ID"
mkdir -p "$SUPERVISOR_DIR"
export MIDTERM_LOCK_FD="$LOCK_FD"
exec "$TRAIN_PYTHON" -m dual_track_opd.midterm_rl.background launch \
  --log "$SUPERVISOR_DIR/driver.log" \
  --status "$SUPERVISOR_DIR/status.json" \
  --pid-receipt "$SUPERVISOR_DIR/pid.json" \
  --cwd "$DUAL_ROOT" --lock-fd "$LOCK_FD" --startup-seconds 2 \
  -- "$TRAIN_PYTHON" "$RUNNER" "${ARGS[@]}"
