# Scripts

## Canonical pinned evaluation entrypoint

```bash
EVAL_CKPT=/path/to/model \
EVAL_RUN_NAME=my_run \
HW_EVAL_ENV=/path/to/env \
HW_JUDGE_MODEL=/path/to/judge \
DTOPD_ASSET_ROOT=/path/to/assets \
DTOPD_EVAL_ROOT=/path/to/results \
bash scripts/eval/run_pinned_eval.sh
```

The default is the seven-task `project15-think-seed43` B6: Think, seed 43,
one generation at temperature 1.0, and checkpoint top-k/top-p defaults. Run
`EVAL_SMOKE=1` first, then full. See `docs/project15_think_seed43.md` for assets,
budgets, and all-15-task selection.

Historical protocols require explicit selection. `b6-mixed` runs v2 GQA/MMMU-Pro
and v1 ReMI/ScienceQA/MindCube/MMBench/MathVerse. `project15` runs the full
15-task v1/offline suite. Both run four independent sampled generations at
temperature 1.0 and report avg@4; do not substitute them for the current default.

The v1 wrapper applies the repository-owned MMBench tag-first patch to the
pinned external `lmms-eval` checkout before starting the judge stage.

The underlying `run_target_benchmarks*.sh` scripts are internal implementation
details. Do not call them directly for new evaluations.

## ReMI strict rescoring

```bash
python scripts/sft_rl/remi_reeval.py \
  --mode exact \
  --jsonl <run>/replay/remi.jsonl \
  --label-jsonl <assets>/remi_replay/raw_responses/qwen3vl8b_ReMI_test_len65536_maxtok1024_raw.jsonl
```

The canonical entrypoint performs this automatically for the four
`remi.repeat_*.jsonl` files and writes `<run>_nojudge/remi_avg4.json`.
It also scores the four MV-MATH repeats with the official-compatible judge and
strict completed-answer gate, then writes `<run>_nojudge/mv_math_avg4.json`.

## Dataset download

Run only on a networked machine:

```bash
HF_HOME=/path/to/hf_cache \
PYTHON=/path/to/python \
bash scripts/sft_rl/download_bench_datasets.sh
```

GPU instances should then set `HF_HUB_OFFLINE=1`.
