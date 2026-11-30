# T1 Base + GRPO: interim B6 results

Snapshot: 2026-11-30 14:21 UTC.

This is an **interim five-of-seven result record**, not the final B6 acceptance
report. GQA, MMMU-Pro, ScienceQA, MMBench, and MathVerse have complete avg@4
metrics. ReMI generation is complete but its official exact aggregate is still
pending; MindCube is still running. No cross-task macro score or method-
superiority claim is made here.

## Run identity and protocol

- Task: T1, Base + GRPO.
- Training completion: `TRAINING_COMPLETION_VALIDATED` at 2026-11-30 05:15:49 UTC.
- Selected role: `final`, global step 400. Final and validation-best both resolve
  to step 400; this record does not claim two independent checkpoint evaluations.
- Checkpoint:
  `/inspire/hdd/global_user/mengweicheng-240108120092/lzy/fc-opd-storage/outputs/midterm-matched-grpo-20261125/own-runs/T1/grpo_full/global_step_400/actor/huggingface`
- Checkpoint config SHA-256:
  `c7dc3c85f254bfa937d47fda1213bf982d7da54b738b406015b6d47ed42c493e`.
- Evaluation run name: `midterm_t1_grpo_full_final_b6_avg4`.
- Protocol: `b6-mixed`, `think_mode=auto`, four independent generations with
  seeds 42/43/44/45, temperature 1.0, averaged as avg@4 (not pass@4).
- HWEval execution commits: `b9ade63d8fa9aecc24da743a58e56c853b9e17c7`
  for the v2/no-judge groups and `7c370fcfc1757b2c9a2e44a3ddb929b7011883e2`
  for the judged sidecar.
- Student serving: vLLM 0.18.0, Torch 2.10.0, OpenAI-compatible API.
- Scoring backend: lmms-eval 0.7.1 at
  `88b23e2bfa16a1edbc16e9e238ed82130b3a4f56`.
- MMBench/MathVerse judge: local `Qwen3-VL-32B-Instruct`, using the pinned
  lmms-eval choice-extraction/judge implementations.

## Completed avg@4 metrics

All values below are displayed on a 0–100 scale. MMBench is native on that
scale; the other metrics are multiplied by 100 only for display. Each avg@4
value was recomputed from the four per-repeat result JSON files and matches the
corresponding `summary.json`.

| Benchmark | Seed 42 | Seed 43 | Seed 44 | Seed 45 | avg@4 | Effective samples/repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GQA (v2) | 61.3134 | 61.3055 | 61.4168 | 61.1782 | **61.3035** | 12,578 / 12,578 |
| MMMU-Pro (v2) | 50.9249 | 49.8844 | 51.3873 | 51.0405 | **50.8092** | 1,730 / 1,730 |
| ScienceQA | 93.8523 | 94.1001 | 93.9514 | 93.9514 | **93.9638** | 2,017 / 2,017 |
| MMBench | 83.2474 | 83.4192 | 83.2474 | 83.3333 | **83.3119** | 4,329 / 4,329 |
| MathVerse | 54.6193 | 54.3909 | 53.7563 | 53.8071 | **54.1434** | 3,940 / 3,940 |

All four runs for each completed benchmark returned zero. Original and
effective sample counts are equal in every row above. The judged sidecar audit
also passed and recorded MMBench=`83.3118556701031` and
MathVerse=`0.5414340101522842`; final adoption into the main seven-task audit
remains pending.

## Dataset and replay sources

| Benchmark | Task/version and source |
| --- | --- |
| GQA | `gqa_v2`; `lmms-lab/GQA`, `testdev_balanced_instructions`, `testdev` split |
| MMMU-Pro | `mmmu_pro_standard_v2`; `MMMU/MMMU_Pro`, `standard (10 options)`, `test` split |
| ScienceQA | `scienceqa_img_offline`; local `assets/datasets/ScienceQA-IMG/data/test-*.parquet` |
| MMBench | `mmbench_en_dev_offline`; local `assets/datasets/MMBench/data/validation-*.parquet`, dev split |
| MathVerse | `mathverse_testmini_offline`; local `assets/datasets/MathVerse/testmini.parquet`, testmini split |
| ReMI | Local `assets/remi_replay/raw_responses/qwen3vl8b_ReMI_test_len65536_maxtok1024_raw.jsonl` plus the pinned local ReMI dataset |
| MindCube | `mindcube_full_offline`; pinned local `assets/datasets/MindCube_lmmseval/full` data |

Logical dataset-manifest hashes recorded by the summaries are:

- v2 merged group: `80401095378eedd8b4d62e7de86ecfd8cfafdc663e3b5f0dd992d8412a36a76f`.
- ReMI/ScienceQA/MindCube group:
  `a9499b3c670f1878b1573dd53ccfaf88244b5a1e136337df4dc7bfb85210b52f`.
- MMBench/MathVerse group:
  `8b8d1eb5cf1b2c4a78ff847eda9423982d0c1b9432ac0ef2ae9fd1def41d83ba`.

## Sample completeness and truncation audit

For lmms-eval sample files, the conservative at-cap proxy is the existing
repository rule `token_counts[0].output_tokens >= max_new_tokens`. ReMI instead
uses its explicit `finish_reason == "length"` field. Counts below cover all four
repeats.

| Benchmark | Generation cap | At-cap counts, seeds 42/43/44/45 | Total at-cap / total rows | Rate |
| --- | ---: | --- | ---: | ---: |
| GQA | 8,192 | 0 / 0 / 0 / 0 | 0 / 50,312 | 0% |
| MMMU-Pro | 16,384 | 5 / 3 / 1 / 1 | 10 / 6,920 | 0.145% |
| ScienceQA | 1,024 | 0 / 0 / 0 / 0 | 0 / 8,068 | 0% |
| MMBench | 8,192 | 0 / 0 / 0 / 0 | 0 / 17,316 | 0% |
| MathVerse | 4,096 | 10 / 7 / 10 / 8 | 35 / 15,760 | 0.222% |
| ReMI, generation only | 16,384 | 0 / 1 / 0 / 0 | 1 / 10,400 | 0.0096% |

The low at-cap rates do not replace the required final sample-level and judge-
validity review. No completed metric above is marked format-limited on the
basis of this audit.

## Pending results and acceptance boundary

- **ReMI:** all four replay files contain exactly 2,600 valid JSON rows, with
  zero generation errors and complete label-sidecar coverage. The formal
  `remi_reeval.py --mode exact --aggregate-mean` result is not yet present;
  `summary.json` correctly remains `official_evaluator_pending`. Do not substitute
  the old `normalized_exact_diagnostic`.
- **MindCube:** full generation is still running; no partial repeat is reported
  as an avg@4 result.
- **B15 extension:** MMSI-Bench, BLINK, MathVista, MMVet, and MV-MATH are a
  separate exploratory extension and are not included in this B6 table.
- Independent reviewer sign-off, the complete seven-task audit, and immutable
  external raw-artifact links are still pending. These interim results must not
  be used alone to claim an advantage over T2/T3 or any other training arm.

## Commands and external evidence

The bound evaluation environment and exact per-repeat commands are recorded in
the external `job.json` and `run_manifest.json` files. The canonical generation
and scoring entrypoint was:

```bash
bash scripts/eval/run_pinned_eval.sh --protocol b6-mixed --think-mode auto
```

The judged group ran through its audited parallel entrypoint:

```bash
bash scripts/hpc/run_midterm_b6_judged_sidecar.sh T1 --execute
```

The truncation audit used the existing read-only utility once per benchmark:

```bash
python scripts/eval/audit_truncation.py \
  --cap <task-max-new-tokens> --json <four-repeat-sample-jsonl-files>
```

Raw outputs remain outside Git under:

```text
/inspire/hdd/global_user/mengweicheng-240108120092/lzy/eval_runs/midterm-matched-grpo-20261125
```

Relevant subdirectories are `midterm_t1_grpo_full_final_b6_avg4` (merged v2),
`..._nojudge` (ReMI/ScienceQA/MindCube), and `..._judged`
(MMBench/MathVerse). No dataset, checkpoint, replay JSONL, raw sample JSONL, or
log is included in this repository commit.
