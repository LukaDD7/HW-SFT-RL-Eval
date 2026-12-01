#!/usr/bin/env bash
set -euo pipefail

HW_EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
LZY_ROOT="/inspire/hdd/global_user/mengweicheng-240108120092/lzy"
DUAL_ROOT="${DUAL_ROOT:-${LZY_ROOT}/projects/Dual-Track-OPD}"
STORAGE_ROOT="${STORAGE_ROOT:-${LZY_ROOT}/fc-opd-storage/outputs/midterm-matched-grpo-20261125}"
RUN_ROOT="${RUN_ROOT:-${STORAGE_ROOT}/own-runs}"
EVAL_OUT="${EVAL_OUT:-${LZY_ROOT}/eval_runs/midterm-matched-grpo-20261125}"
HW_EVAL_ENV="${HW_EVAL_ENV:-${LZY_ROOT}/envs/vision-opd-cu128}"
CONTROL_PYTHON="${CONTROL_PYTHON:-${HW_EVAL_ENV}/bin/python}"
TRAIN_PYTHON="${TRAIN_PYTHON:-${LZY_ROOT}/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python}"

export HW_EVAL_ROOT HW_EVAL_ENV SFT_RL_EVAL_ENV="$HW_EVAL_ENV"
export EVAL_CUDA_TOOLCHAIN="${EVAL_CUDA_TOOLCHAIN:-${LZY_ROOT}/envs/cuda128-toolchain}"
export SFT_RL_CUDA_TOOLCHAIN="$EVAL_CUDA_TOOLCHAIN"
export DTOPD_DATASET_ROOT="${DTOPD_DATASET_ROOT:-${LZY_ROOT}/dataset}"
export EVAL_HF_CACHE="${EVAL_HF_CACHE:-${LZY_ROOT}/.cache/huggingface}"
export HF_HOME="${HF_HOME:-${EVAL_HF_CACHE}}"
export SFT_RL_HF_CACHE="$EVAL_HF_CACHE"
export SFT_RL_JUDGE_HF="${SFT_RL_JUDGE_HF:-${LZY_ROOT}/models/Qwen3-VL-32B-Instruct}"
export EVAL_GPU="${EVAL_GPU:-0}" EVAL_V2_SECOND_GPU="${EVAL_V2_SECOND_GPU:-1}" EVAL_JUDGE_GPU="${EVAL_JUDGE_GPU:-2}"
export EVAL_PORT="${EVAL_PORT:-8000}" EVAL_V2_SECOND_PORT="${EVAL_V2_SECOND_PORT:-8001}" EVAL_JUDGE_PORT="${EVAL_JUDGE_PORT:-8002}"
export EVAL_V2_PARALLEL=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$HW_EVAL_ROOT/src"

usage() {
  cat <<'EOF'
Wait for the bound aligned full-GRPO supervisor, validate its completion, run seven-task
B6 smoke, audit results, then run full B6. All paths and offline environment are built in.
The default evaluates final step 400 only; best is a separate explicit evaluation.
Formal runs default to Think and use the allocated GPUs. Select --think-mode auto
and set EVAL_GPU_IDS= for an original native two-shard resume.

  bash scripts/hpc/run_midterm_grpo_eval_followup.sh T1 --execute
  bash scripts/hpc/run_midterm_grpo_eval_followup.sh T1 --role best --execute

Remove --execute for a non-launching plan. T5 is supported after its aligned GRPO full
has been launched through the matching detached supervisor. Training nonzero exit or an
invalid completion prevents all eval. Smoke failure/result-audit failure prevents full.
The command returns after starting its own detached supervisor; this does not mean eval
has completed. Do not add nohup, &, or disown. After a failed partial smoke only, use
--execute --resume-smoke to reuse checkpoint-matched outputs; full outputs never resume.
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 2
}

TASK="${1:-}"
if [[ "$TASK" == "-h" || "$TASK" == "--help" ]]; then
  usage
  exit 0
fi
[[ "$TASK" == "T1" || "$TASK" == "T5" ]] || { usage; exit 2; }
shift
ROLE=final
THINK_MODE=""
EXECUTE=0
RESUME_SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --role)
      [[ $# -ge 2 ]] || die "--role needs final or best"
      ROLE="$2"
      shift 2
      ;;
    --execute) EXECUTE=1; shift ;;
    --think-mode)
      [[ $# -ge 2 ]] || die "--think-mode needs auto, think or no-think"
      THINK_MODE="$2"
      shift 2
      ;;
    --resume-smoke) RESUME_SMOKE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done
[[ "$ROLE" == "final" || "$ROLE" == "best" ]] || die "--role must be final or best"
if [[ "$TASK" == "T1" ]]; then
  TRAINING_CONFIG="$DUAL_ROOT/configs/experiment/midterm_t1_base_grpo_aligned_v2.yaml"
else
  TRAINING_CONFIG="$DUAL_ROOT/configs/experiment/midterm_t5_base_sft_grpo_aligned_v2.yaml"
fi
[[ -x "$CONTROL_PYTHON" ]] || die "Evaluation control Python is not executable: $CONTROL_PYTHON"

ARGS=(
  --task "$TASK" --role "$ROLE"
  --hw-root "$HW_EVAL_ROOT" --dual-root "$DUAL_ROOT"
  --run-root "$RUN_ROOT" --eval-root "$EVAL_OUT"
  --training-config "$TRAINING_CONFIG" --train-python "$TRAIN_PYTHON"
  --eval-env "$HW_EVAL_ENV"
  --poll-seconds "${FOLLOWUP_POLL_SECONDS:-30}"
  --startup-seconds "${FOLLOWUP_STARTUP_SECONDS:-2}"
)
if [[ "$RESUME_SMOKE" == "1" ]]; then
  ARGS+=(--resume-smoke)
fi
if [[ -n "$THINK_MODE" ]]; then
  ARGS+=(--think-mode "$THINK_MODE")
fi
if [[ -n "${TRAIN_SUPERVISOR_DIR:-}" ]]; then
  ARGS+=(--train-supervisor-dir "$TRAIN_SUPERVISOR_DIR")
fi
if [[ -n "${FOLLOWUP_JOB_ID:-}" ]]; then
  ARGS+=(--job-id "$FOLLOWUP_JOB_ID")
fi
if [[ "$EXECUTE" == "1" ]]; then
  ACTION=launch
else
  ACTION=plan
fi
exec "$CONTROL_PYTHON" -m dual_track_opd.eval.midterm_b6_followup "$ACTION" "${ARGS[@]}"
