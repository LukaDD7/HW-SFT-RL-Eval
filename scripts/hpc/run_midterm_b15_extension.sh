#!/usr/bin/env bash
set -euo pipefail

HW_EVAL_ROOT="${HW_EVAL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
LZY_ROOT="/inspire/hdd/global_user/mengweicheng-240108120092/lzy"
EVAL_OUT="${EVAL_OUT:-${LZY_ROOT}/eval_runs/midterm-matched-grpo-20261125}"
HW_EVAL_ENV="${HW_EVAL_ENV:-${LZY_ROOT}/envs/vision-opd-cu128}"
CONTROL_PYTHON="${CONTROL_PYTHON:-${HW_EVAL_ENV}/bin/python}"

export HW_EVAL_ROOT HW_EVAL_ENV SFT_RL_EVAL_ENV="$HW_EVAL_ENV"
export EVAL_CUDA_TOOLCHAIN="${EVAL_CUDA_TOOLCHAIN:-${LZY_ROOT}/envs/cuda128-toolchain}"
export SFT_RL_CUDA_TOOLCHAIN="$EVAL_CUDA_TOOLCHAIN"
export DTOPD_DATASET_ROOT="${DTOPD_DATASET_ROOT:-${LZY_ROOT}/dataset}"
export EVAL_HF_CACHE="${EVAL_HF_CACHE:-${LZY_ROOT}/.cache/huggingface}"
export HF_HOME="${HF_HOME:-${EVAL_HF_CACHE}}"
export SFT_RL_HF_CACHE="$EVAL_HF_CACHE"
export SFT_RL_JUDGE_HF="${SFT_RL_JUDGE_HF:-${LZY_ROOT}/models/Qwen3-VL-32B-Instruct}"
export B15_A_GPU="${B15_A_GPU:-5}" B15_A_PORT="${B15_A_PORT:-8005}"
export B15_B_GPU="${B15_B_GPU:-6}" B15_B_PORT="${B15_B_PORT:-8006}"
export B15_JUDGE_GPU="${B15_JUDGE_GPU:-7}" B15_JUDGE_PORT="${B15_JUDGE_PORT:-8007}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$HW_EVAL_ROOT/src"

usage() {
  cat <<'EOF'
Run five independent Project15 extension benchmarks, defaulting to Think.
An eight-GPU allocation runs after audited full B6 on the same node.
EVAL_GPU_IDS= selects the three legacy devices for overlap with active full B6.
Select --think-mode auto to recover an original native-prompt run.
VQA-v2, DynaMath and ViewSpatial are excluded.
Results do not alter the original seven-task B6 manifest or score. MV-MATH is diagnostic.

  bash scripts/hpc/run_midterm_b15_extension.sh T1 --execute
  bash scripts/hpc/run_midterm_b15_extension.sh T1 --resume-smoke --execute

Each worker requires a smoke audit before full.
--resume-smoke selects the unique failed original job bound to the active B6 source,
reaudits and reuses its successful smoke subprocesses, then creates a new job
for full only. Use --resume-job-dir PATH to disambiguate. It never overwrites or
resumes partial full outputs; existing full output is rejected.
The command returns after starting a detached supervisor; this does not mean Eval finished.
Remove --execute for a non-launching plan. Do not add nohup, &, or disown.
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
EXECUTE=0
THINK_MODE=""
FOLLOWUP_JOB_DIR=""
JOB_ID=""
RESUME_SMOKE=0
RESUME_JOB_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --think-mode)
      [[ $# -ge 2 ]] || die "--think-mode needs auto, think or no-think"
      THINK_MODE="$2"
      shift 2
      ;;
    --followup-job-dir)
      [[ $# -ge 2 ]] || die "--followup-job-dir needs a path"
      FOLLOWUP_JOB_DIR="$2"
      shift 2
      ;;
    --job-id)
      [[ $# -ge 2 ]] || die "--job-id needs a value"
      JOB_ID="$2"
      shift 2
      ;;
    --resume-smoke) RESUME_SMOKE=1; shift ;;
    --resume-job-dir)
      [[ $# -ge 2 ]] || die "--resume-job-dir needs a path"
      RESUME_JOB_DIR="$2"
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done
[[ -x "$CONTROL_PYTHON" ]] || die "Evaluation control Python is not executable: $CONTROL_PYTHON"

ARGS=(
  --task "$TASK" --hw-root "$HW_EVAL_ROOT" --eval-root "$EVAL_OUT" --eval-env "$HW_EVAL_ENV"
)
if [[ -n "$FOLLOWUP_JOB_DIR" ]]; then
  ARGS+=(--followup-job-dir "$FOLLOWUP_JOB_DIR")
fi
if [[ -n "$THINK_MODE" ]]; then
  ARGS+=(--think-mode "$THINK_MODE")
fi
if [[ -n "$JOB_ID" ]]; then
  ARGS+=(--job-id "$JOB_ID")
fi
if [[ "$RESUME_SMOKE" == "1" ]]; then
  ARGS+=(--resume-smoke)
fi
if [[ -n "$RESUME_JOB_DIR" ]]; then
  ARGS+=(--resume-job-dir "$RESUME_JOB_DIR")
fi
if [[ "$EXECUTE" == "1" ]]; then
  ACTION=launch
else
  ACTION=plan
fi
exec "$CONTROL_PYTHON" -m dual_track_opd.eval.midterm_b15_extension "$ACTION" "${ARGS[@]}"
