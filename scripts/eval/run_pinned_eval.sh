#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export HW_EVAL_ROOT="$REPO_ROOT"
cd "$REPO_ROOT"

usage() {
  cat <<'EOF'
Usage:
  EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_run HW_EVAL_ENV=/path/to/env \
  HW_JUDGE_MODEL=/path/to/judge DTOPD_ASSET_ROOT=/path/to/assets \
  DTOPD_EVAL_ROOT=/path/to/results \
    bash scripts/eval/run_pinned_eval.sh

  EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_run HW_EVAL_ENV=/path/to/env \
    bash scripts/eval/run_pinned_eval.sh --protocol b6-mixed

  EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_run HW_EVAL_ENV=/path/to/env \
    bash scripts/eval/run_pinned_eval.sh --protocol project15

  EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_run HW_EVAL_ENV=/path/to/env \
    bash scripts/eval/run_pinned_eval.sh --protocol project15-complement

  EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_run HW_EVAL_ENV=/path/to/env \
    bash scripts/eval/run_pinned_eval.sh --protocol project15-extension

  EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_run HW_EVAL_ENV=/path/to/env \
    bash scripts/eval/run_pinned_eval.sh --protocol project15-think-seed43 \
      --think-mode think --stage b6

Protocols:
  project15-think-seed43  Default. Team H200 protocol: Think, seed 43, one generation
  b6-mixed   Historical midterm seven: avg@4 with seeds 42-45
  project15  Historical 15-task Project15 v1/offline avg@4 suite
  project15-complement  6 Project15 tasks not covered by the midterm B6
  project15-extension  5 selected tasks, excluding VQA-v2; results stay outside B6

Prompt adapter:
  --think-mode auto|think|no-think
  Default: EVAL_THINK_MODE, then SFT_RL_THINK_MODE, then think for B6/extension.
  project15-think-seed43 requires think. Set EVAL_PLAN_ONLY=1 for its task plan.
  --stage b6|complement selects one stage and may be repeated; default: b6.
  Select all 15 explicitly with --stage b6 --stage complement.
  Stage selection is supported only by project15-think-seed43.
  The historical project15 and project15-complement protocols default to auto.
  Think uses the Open-MOPD prompt. B6 and Project15 support think/no-think
  comparison arms; all modes share each protocol's output budgets.
  Use a different EVAL_RUN_NAME for each mode or changed generation budget.

GPU allocation for b6-mixed and project15-extension:
  EVAL_GPU_IDS=0,1,2,3,4,5,6,7  Explicit allocation, or use CUDA_VISIBLE_DEVICES.
  A full node is detected automatically. EVAL_GPU_IDS= selects legacy GPU routing.
  EVAL_WORKERS_PER_GPU=8        Concurrent generation requests per replica per client.
EOF
}

protocol="project15-think-seed43"
think_mode="${EVAL_THINK_MODE:-${SFT_RL_THINK_MODE:-}}"
stages=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --protocol)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      protocol="$2"
      shift 2
      ;;
    --think-mode)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      think_mode="$2"
      shift 2
      ;;
    --stage)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      stages+=("--stage" "$2")
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

case "$protocol" in
  b6-mixed|project15|project15-complement|project15-extension|project15-think-seed43) ;;
  *) echo "Unknown protocol: $protocol" >&2; usage; exit 2 ;;
esac
if [[ ${#stages[@]} -gt 0 && "$protocol" != "project15-think-seed43" ]]; then
  echo "FATAL: --stage is supported only by project15-think-seed43" >&2
  exit 2
fi
if [[ -z "$think_mode" ]]; then
  case "$protocol" in
    b6-mixed|project15-extension|project15-think-seed43) think_mode=think ;;
    *) think_mode=auto ;;
  esac
fi
case "$think_mode" in
  auto|think|no-think) ;;
  *) echo "Invalid --think-mode: $think_mode" >&2; exit 2 ;;
esac
export EVAL_THINK_MODE="$think_mode" SFT_RL_THINK_MODE="$think_mode"

EVAL_ENV="${HW_EVAL_ENV:-}"
[[ -n "${EVAL_ENV}" ]] || { echo "FATAL: set HW_EVAL_ENV" >&2; exit 1; }
PY="${EVAL_ENV}/bin/python"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

if [[ "$protocol" == "project15-think-seed43" ]]; then
  [[ "$think_mode" == think ]] || { echo "FATAL: project15-think-seed43 requires Think mode" >&2; exit 2; }
  if [[ ${#stages[@]} -eq 0 ]]; then
    stages=(--stage b6)
  fi
  exec "${PY}" -m dual_track_opd.eval.team_project15 "${stages[@]}"
fi

# Canonical preflight: fail before loading any vLLM process when the selected
# environment, CUDA toolchain, or ignored/local benchmark assets are missing.
# Both CUDA names are exported because v2 reads EVAL_CUDA_TOOLCHAIN while the
# historical v1 runner reads SFT_RL_CUDA_TOOLCHAIN.
CUDA_TOOLCHAIN="${EVAL_CUDA_TOOLCHAIN:-${SFT_RL_CUDA_TOOLCHAIN:-${CUDA_TOOLCHAIN:-/usr/local/cuda}}}"
DATASET_ROOT="${DTOPD_DATASET_ROOT:-${REPO_ROOT}/assets/datasets}"
"${PY}" -m dual_track_opd.eval.runtime_preflight \
  --environment "${EVAL_ENV}" \
  --cuda-toolchain "${CUDA_TOOLCHAIN}" \
  --repo-root "${REPO_ROOT}" \
  --protocol "${protocol}" \
  --dataset-root "${DATASET_ROOT}"
export EVAL_CUDA_TOOLCHAIN="${CUDA_TOOLCHAIN}"
export SFT_RL_CUDA_TOOLCHAIN="${CUDA_TOOLCHAIN}"
export DTOPD_DATASET_ROOT="${DATASET_ROOT}"

# v1 and v2 runners historically used different cache variable names. Export
# both from the single canonical EVAL_HF_CACHE so B6-mixed does not lose the
# dataset cache between the v2 and v1 stages.
if [[ -n "${EVAL_HF_CACHE:-}" ]]; then
  export SFT_RL_HF_CACHE="${SFT_RL_HF_CACHE:-${EVAL_HF_CACHE}}"
fi

# Keep both stages of B6-mixed under one output root and one run name.  The
# underlying v1/v2 runners have different historical defaults, so exposing only
# this canonical entrypoint makes the protocol boundary explicit.
export DTOPD_EVAL_ROOT="${DTOPD_EVAL_ROOT:-${DTOPD_ROOT:-${REPO_ROOT}}/eval_runs/vision_opd_project_baseline}"
case "$protocol" in
  b6-mixed)
    default_run_name="b6_midterm7_avg4"
    ;;
  project15)
    default_run_name="project15_avg4"
    ;;
  project15-complement)
    default_run_name="project15_complement_avg4"
    ;;
  project15-extension)
    default_run_name="project15_extension_avg4"
    ;;
esac
mode_suffix=""
if [[ "$think_mode" != "auto" ]]; then
  mode_suffix="_${think_mode}"
fi
export EVAL_RUN_NAME="${EVAL_RUN_NAME:-${default_run_name}${mode_suffix}}"

# Historical runs accidentally used literal closing braces in DTOPD_EVAL_ROOT.
# Refuse that pattern so future runs cannot silently create another
# `vision_opd_project_baseline}}...` directory.
if [[ "${DTOPD_EVAL_ROOT:-}" == *'}'* ]]; then
  echo "FATAL: DTOPD_EVAL_ROOT must not contain literal '}' characters" >&2
  echo "       Use a clean path or symlink, e.g.:" >&2
  echo "       ln -sfn <existing-output-root> /path/to/clean-output-root" >&2
  exit 2
fi

gpu_ids=""
if [[ "$protocol" == "b6-mixed" || "$protocol" == "project15-extension" ]]; then
  gpu_ids=$("${PY}" -m dual_track_opd.eval.gpu_resources)
fi
if [[ -n "$gpu_ids" ]]; then
  IFS=, read -r -a devices <<< "$gpu_ids"
  workers_per_gpu="${EVAL_WORKERS_PER_GPU:-8}"
  if [[ ! "$workers_per_gpu" =~ ^[1-9][0-9]{0,2}$ ]]; then
    echo "FATAL: EVAL_WORKERS_PER_GPU must be a positive integer below 1000" >&2
    exit 2
  fi
fi

use_v1_gpu_allocation() {
  if [[ -z "$gpu_ids" ]]; then
    return
  fi
  if [[ -n "$1" || ",$2," == *,mv_math,* ]]; then
    export EVAL_GPU="${gpu_ids%,*}" EVAL_JUDGE_GPU="${devices[-1]}"
    export EVAL_DATA_PARALLEL_SIZE="$((${#devices[@]} - 1))"
    export SFT_RL_PARALLEL_GROUPS=1
  else
    export EVAL_GPU="$gpu_ids" EVAL_DATA_PARALLEL_SIZE="${#devices[@]}"
  fi
  export EVAL_CLIENT_WORKERS="$((EVAL_DATA_PARALLEL_SIZE * workers_per_gpu))"
}

score_remi_avg4() {
  local suffix=""
  if [[ "${EVAL_SMOKE:-${SFT_RL_SMOKE:-0}}" == "1" ]]; then
    suffix="_smoke"
  fi
  local run_dir="${DTOPD_EVAL_ROOT}/${EVAL_RUN_NAME}${suffix}_nojudge"
  local -a files=( "${run_dir}"/replay/remi.repeat_*.jsonl )
  local -a existing=()
  local file
  for file in "${files[@]}"; do
    [[ -f "${file}" ]] && existing+=( "${file}" )
  done
  if [[ ${#existing[@]} -eq 0 ]]; then
    return 0
  fi
  if [[ ${#existing[@]} -ne 4 ]]; then
    echo "FATAL: ReMI avg@4 requires 4 replay files, found ${#existing[@]} in ${run_dir}/replay" >&2
    return 1
  fi

  "${PY}" scripts/sft_rl/remi_reeval.py \
    --mode exact \
    --jsonl "${existing[0]}" \
    --jsonl "${existing[1]}" \
    --jsonl "${existing[2]}" \
    --jsonl "${existing[3]}" \
    --label-jsonl assets/remi_replay/raw_responses/qwen3vl8b_ReMI_test_len65536_maxtok1024_raw.jsonl \
    --aggregate-mean \
    --out "${run_dir}/remi_avg4.json"

  "${PY}" -m dual_track_opd.eval.project_summary "${run_dir}" \
    --config configs/eval/project_vision_opd.yaml
}

case "$protocol" in
  b6-mixed)
    export V2_BENCHMARKS=gqa,mmmu_pro
    if [[ -n "$gpu_ids" ]]; then
      EVAL_GPU="$gpu_ids" EVAL_DATA_PARALLEL_SIZE="${#devices[@]}" \
      EVAL_CLIENT_WORKERS="$(("${#devices[@]}" * workers_per_gpu))" \
        bash scripts/eval/run_target_benchmarks_v2.sh
    elif [[ "${EVAL_V2_PARALLEL:-1}" == "1" ]]; then
      bash scripts/eval/run_target_benchmarks_v2_parallel.sh
    else
      bash scripts/eval/run_target_benchmarks_v2.sh
    fi
    use_v1_gpu_allocation mmbench,mathverse remi,scienceqa,mindcube
    SFT_RL_BENCHMARKS=remi,scienceqa,mindcube \
    SFT_RL_JUDGE_BENCHMARKS=mmbench,mathverse \
    SFT_RL_EVAL_CONFIG=configs/eval/project_vision_opd.yaml \
      bash scripts/eval/run_target_benchmarks.sh
    score_remi_avg4
    ;;
  project15)
    SFT_RL_BENCHMARKS=viewspatial,mindcube,gqa,vqav2,scienceqa,mv_math,dynamath,mmsi_bench,blink,mmmu_pro,remi \
    SFT_RL_JUDGE_BENCHMARKS=mathverse,mathvista,mmbench,mmvet \
    SFT_RL_EVAL_CONFIG=configs/eval/project_vision_opd.yaml \
      bash scripts/eval/run_target_benchmarks.sh
    score_remi_avg4
    ;;
  project15-complement)
    SFT_RL_BENCHMARKS=vqav2,mv_math,mmsi_bench,blink \
    SFT_RL_JUDGE_BENCHMARKS=mathvista,mmvet \
    SFT_RL_EVAL_CONFIG=configs/eval/project_vision_opd.yaml \
      bash scripts/eval/run_target_benchmarks.sh
    ;;
  project15-extension)
    use_v1_gpu_allocation "${SFT_RL_JUDGE_BENCHMARKS-mathvista,mmvet}" "${SFT_RL_BENCHMARKS-mv_math,mmsi_bench,blink}"
    SFT_RL_BENCHMARKS="${SFT_RL_BENCHMARKS-mv_math,mmsi_bench,blink}" \
    SFT_RL_JUDGE_BENCHMARKS="${SFT_RL_JUDGE_BENCHMARKS-mathvista,mmvet}" \
    SFT_RL_EVAL_CONFIG=configs/eval/project15_extension.yaml \
      bash scripts/eval/run_target_benchmarks.sh
    ;;
esac
