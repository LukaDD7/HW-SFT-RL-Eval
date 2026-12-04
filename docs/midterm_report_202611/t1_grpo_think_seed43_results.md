# T1 Base + GRPO: Think seed-43 seven-task B6

Snapshot: 2026-12-04 UTC.

This is the current single-generation T1 result record. The seven full results
and their smoke run passed the automated result validator. It supersedes the
[old auto/avg@4 record](t1_grpo_b6_results.md) for this round's protocol; those
historical numbers and existing auto-mode T2/T3 numbers must not be relabeled or
compared as if they came from this run. Independent reviewer sign-off remains a
separate acceptance gate.

## Identity and execution

| Field | Value |
| --- | --- |
| Arm / checkpoint | T1 Base + GRPO, final global step 400 HF export |
| Checkpoint | `/inspire/hdd/global_user/mengweicheng-240108120092/lzy/fc-opd-storage/outputs/midterm-shared-30k-20261201/own-runs/T1/grpo_full/global_step_400/actor/huggingface` |
| HWEval revision | `17d92aa1f812491967478509e3bd53ae27e6d703` (PR #26) |
| Protocol / run | `project15-think-seed43-v1`, B6 only / `t1_think_seed43_midterm7_model_defaults` |
| Generation | Think, seed 43, one generation per benchmark, temperature 1.0; no avg@4 |
| Sampling defaults | Server `generation_config=auto`; checkpoint `top_k=20`, `top_p=0.8`; requests do not override either |
| Backend | vLLM 0.18.0, Torch 2.10.0, OpenAI-compatible API, 65,536-token context |
| Scorer | lmms-eval `88b23e2bfa16a1edbc16e9e238ed82130b3a4f56`, with tag-first and fail-closed MMBench patches |
| Judge | Local `Qwen3-VL-32B-Instruct` for MMBench and MathVerse |
| Hardware / qz job | One node, 8×H200 / `job-39e1468c-b906-4d3f-b826-6bea44ac6389` |
| Completion | Job succeeded at 2026-12-04T01:10:26Z; manifest `completed`, 48/48 shards, seven benchmarks |
| Run identity SHA-256 | `cbe282df50db2fc8e6065da394edea83ed11eb4e8acf78cc3f0382480d26af8f` |

The checkpoint path and file identity are recorded in the external run manifest.
The assets manifest records the local benchmark files and immutable Hub snapshot
revisions. ReMI uses its pinned local replay source; ScienceQA and MindCube use
local parquet assets; the other tasks use the pinned local snapshots.

## Full results

All scores are shown on a 0–100 scale. `Completed / expected` is the full sample
denominator, not a smoke count. Truncation means `finish_reason=length`; its rate
uses the same full denominator. Every row below is complete.

| Benchmark | Score (%) | Max new tokens | Completed / expected | Truncation n (rate) | Scorer |
| --- | ---: | ---: | ---: | ---: | --- |
| MMMU-Pro | 49.6532 | 32,768 | 1,730 / 1,730 | 10 (0.5780%) | `mmmu_acc`, deterministic tag/direct |
| MMBench | 87.0275 | 16,384 | 4,329 / 4,329 | 0 (0%) | CircularEval, judged choice extraction |
| ReMI | 45.5769 | 32,768 | 2,600 / 2,600 | 8 (0.3077%) | `exact_accuracy_full_denominator`; 1,185 correct |
| MathVerse | 52.3858 | 16,384 | 3,940 / 3,940 | 35 (0.8883%) | Judged choice extraction |
| GQA | 59.8823 | 16,384 | 12,578 / 12,578 | 0 (0%) | `exact_match`, deterministic tag/direct |
| ScienceQA | 95.4883 | 4,096 | 2,017 / 2,017 | 0 (0%) | Deterministic final-choice extraction |
| MindCube | 28.1176 | 8,192 | 21,154 / 21,154 | 1 (0.0047%) | `overall_accuracy`, deterministic final-choice extraction |

All observed truncation rates are below 1%; no row is marked format-limited on
that basis. These are complete automated-validation results, not a cross-method
ranking or independent research sign-off. Smoke results are excluded from the
table. The old
`normalized_exact_diagnostic` ReMI value is not used.

## Commands and evidence

The reviewed entrypoint is equivalent to the unified no-argument default on
latest `main`:

```bash
EVAL_CKPT=/path/to/immutable/checkpoint \
EVAL_RUN_NAME=t1_think_seed43_midterm7_model_defaults \
HW_EVAL_ENV=/path/to/env \
HW_JUDGE_MODEL=/path/to/Qwen3-VL-32B-Instruct \
DTOPD_ASSET_ROOT=/path/to/benchmark/assets \
DTOPD_EVAL_ROOT=/path/to/external/results \
bash scripts/eval/run_pinned_eval.sh \
  --protocol project15-think-seed43 --think-mode think --stage b6
```

`EVAL_SMOKE=1` was run and validated first, then the same command without that
flag ran full evaluation. The team runner invokes the following ReMI strict
scoring form on its single complete replay:

```bash
python scripts/sft_rl/remi_reeval.py \
  --mode exact \
  --jsonl <run>/b6/remi/full/replay/remi.jsonl \
  --label-jsonl <assets>/remi_replay/raw_responses/qwen3vl8b_ReMI_test_len65536_maxtok1024_raw.jsonl \
  --aggregate-mean \
  --out <run>/b6/remi/full/remi_seed43.json
```

All evidence remains outside Git at:

```text
/inspire/hdd/global_user/mengweicheng-240108120092/lzy/eval-runs/project15-think-seed43-20261203/results/t1_think_seed43_midterm7_model_defaults/
```

In particular, retain `run_manifest.json`, `summary.json`, `summary.csv`,
`pipeline.jsonl`, the server prompt checks, and per-shard generation/scoring
receipts. No raw response, replay JSONL, benchmark output, log, dataset, or model
weight is committed here.

## T2/T3 comparability requirement

T2 and T3 must rerun their concrete final checkpoints from latest `main` using
the no-protocol-argument command in [the shared acceptance contract](retraining/task_acceptance.md).
That default is the same seven-task Think, seed 43, single-generation,
temperature 1.0 and model-default top-k/top-p protocol used here. Their existing
`auto` or avg@4 tables remain historical evidence only and cannot fill this
round's result table. A new T2/T3 result needs the same smoke, full-denominator,
truncation, judge/scorer, and independent-review checks before comparison.
