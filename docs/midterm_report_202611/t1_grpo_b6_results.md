# T1 Base + GRPO: B6 interim and B15 extension results

Snapshot: 2026-12-01 UTC.

This record combines an **interim six-of-seven B6 result set** with the
**five-task B15 extension result set**. It is not the final B6 acceptance
report. GQA, MMMU-Pro, ScienceQA, MMBench, MathVerse, and ReMI have complete
avg@4 metrics; MindCube has not completed four repeats. All five B15 metrics
are present and its controller result is PASS, subject to the report-validity
boundary below. No cross-suite macro score or method-superiority claim is made
here.

The [machine-readable per-seed ledger](t1_grpo_per_seed_results.csv) records all
completed B6/B15 primary metrics and the two incomplete MindCube seed states.
All ledger values use the 0–100 scale; empty cells denote no result, never zero.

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
value was recomputed from the four repeat outputs and matches its corresponding
`summary.json` or official ReMI aggregate.

| Benchmark | Seed 42 | Seed 43 | Seed 44 | Seed 45 | avg@4 | Effective samples/repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GQA (v2) | 61.3134 | 61.3055 | 61.4168 | 61.1782 | **61.3035** | 12,578 / 12,578 |
| MMMU-Pro (v2) | 50.9249 | 49.8844 | 51.3873 | 51.0405 | **50.8092** | 1,730 / 1,730 |
| ScienceQA | 93.8523 | 94.1001 | 93.9514 | 93.9514 | **93.9638** | 2,017 / 2,017 |
| MMBench | 83.2474 | 83.4192 | 83.2474 | 83.3333 | **83.3119** | 4,329 / 4,329 |
| MathVerse | 54.6193 | 54.3909 | 53.7563 | 53.8071 | **54.1434** | 3,940 / 3,940 |
| ReMI (exact) | 27.8846 | 28.6154 | 28.1154 | 28.5385 | **28.2885** | 2,600 / 2,600 |

ReMI uses official task-aware exact matching with the full 2,600-row denominator
and is an internal diagnostic excluded from category macro scores. Correct
counts are 725/744/731/742. Each repeat has 2,492 extractable answers
(95.8462%) and zero generation errors; unextractable rows remain in the
denominator.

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
| ReMI | 16,384 | 0 / 1 / 0 / 0 | 1 / 10,400 | 0.0096% |

The low at-cap rates do not replace the required final sample-level and judge-
validity review. No completed metric above is marked format-limited on the
basis of this audit.

## MindCube per-seed interim results

Only seeds 42 and 43 have complete MindCube result JSON files. Their overall
scores and the incomplete seed states are included in the
[per-seed CSV](t1_grpo_per_seed_results.csv). Subtask metrics below use the
same 0–100 display scale. No two-seed mean is reported: these are interim
per-seed results, not avg@4.

| Seed | Status | Overall | Around | Among | Rotation | Original / effective samples | At-cap / rows (cap 1,024) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | Complete | 34.6507 | 29.2670 | 35.1406 | 35.7077 | 21,154 / 21,154 | 0 / 21,154 |
| 43 | Complete | 34.6034 | 29.2135 | 35.1022 | 35.5227 | 21,154 / 21,154 | 0 / 21,154 |
| 44 | Started; no result | — | — | — | — | — | — |
| 45 | Not started | — | — | — | — | — | — |

Seed 44 started on 2026-11-30 but did not produce a result; seed 45 was not
started. The two completed repeats have zero at-cap rows under the repository's
conservative output-token proxy.

## B15 extension results (separate from B6)

The B15 extension evaluated the same final step-400 checkpoint under
`project15-extension`, with the same four seeds and temperature 1.0. Its five
metrics are complete. They are **not** part of the seven-task B6 score.

MMSI-Bench, BLINK, and MV-MATH values below are multiplied by 100 for display;
MathVista and MMVet are native on the 0–100 scale. Each avg@4 value was
recomputed from the four repeat files and matches the corresponding summary or
strict MV-MATH aggregate.

| Benchmark | Seed 42 | Seed 43 | Seed 44 | Seed 45 | avg@4 | Scored rows/repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MMSI-Bench | 31.0000 | 30.6000 | 30.4000 | 30.6000 | **30.6500** | 1,000 |
| BLINK | 66.3173 | 66.4923 | 66.6477 | 66.4494 | **66.4767** | 1,901 |
| MathVista | 73.7000 | 73.7000 | 73.7333 | 72.7000 | **73.4583** | 3,000 |
| MMVet | 76.0550 | 76.1468 | 79.1284 | 75.5963 | **76.7317** | 218 |
| MV-MATH | 41.3141 | 42.5585 | 42.3594 | 43.6536 | **42.4714** | 2,009 |

Primary metrics are MMSI-Bench `average`, BLINK `blink_acc` (equal weight over
14 subtasks), MathVista `llm_as_judge_eval`, MMVet `gpt_eval_score`, and
MV-MATH `strict_weighted_accuracy`. MathVista reports three prompt variants
(CoT, format, and solution), each with 1,000 testmini questions. MMSI-Bench and
BLINK are deterministic. MathVista/MMVet use the pinned judge implementation
with local `Qwen3-VL-32B-Instruct`; MV-MATH uses its official judge
implementation with the same local judge model and the strict completed-answer
gate.

### B15 dataset and replay sources

| Benchmark | Task/version and source |
| --- | --- |
| MMSI-Bench | `mmsi_bench_offline`; local `assets/datasets/MMSI-Bench/MMSI_Bench.parquet` |
| BLINK | `blink_offline`; 14 local `assets/datasets/BLINK/*/val-*.parquet` subsets |
| MathVista | `mathvista_testmini_offline`; local `assets/datasets/MathVista/data/testmini-*.parquet` |
| MMVet | `mmvet_offline`; local `assets/datasets/MMVet/data/test-*.parquet` |
| MV-MATH | `replay_openai`; local `assets/remi_replay/raw_responses/qwen3vl8b_MV_MATH_len65536_maxtok1024_raw.jsonl` plus the pinned local MV-MATH dataset |

The B15 logical dataset-manifest hashes are
`46979116b58571846250e5b795f92c3291abef3c5f3293eea6a72707dc24c84b`
(MMSI-Bench/BLINK),
`f25fb4fbf627b8008930de1b2ec5b58e66c88b5d765a4b71817197ae73ebe4cc`
(MathVista/MMVet), and
`36e7d3c176bf8be772e4b1f165367b90a47819f300f4cae8900d2dfb44ef85d2`
(MV-MATH).

### B15 sample completeness and validity audit

For the four lmms-eval benchmarks, original and effective counts are equal.
The same conservative `token_counts[0].output_tokens >= max_new_tokens` proxy
used above gives:

| Benchmark | Generation cap | At-cap / total rows | Rate |
| --- | ---: | ---: | ---: |
| MMSI-Bench | 2,048 | 0 / 4,000 | 0% |
| BLINK | 2,048 | 0 / 7,604 | 0% |
| MathVista | 4,096 | 22 / 12,000 | 0.183% |
| MMVet | 2,048 | 0 / 872 | 0% |

MathVista at-cap counts by seed 42/43/44/45 are **6 / 8 / 4 / 4**, respectively;
each seed contains 3,000 scored rows across its three prompt variants.

For MV-MATH, the required strict audit reports **22 / 8,036 completion-gated
rows (0.274%)** and **zero judge-unparsed-or-unextracted rows**. Its
completion-gated count is not relabeled as the lmms-eval at-cap proxy.

The B15 controller exited with return code 0 and result status `PASS` at
2026-11-30 15:59:11 UTC. These checks establish result-file and sample
accounting; independent judge-validity review and reviewer sign-off remain
separate formal-report gates.

## Pending results and acceptance boundary

- **MindCube:** seeds 42 and 43 have the complete per-seed results tabulated
  above. Seed 44 started on 2026-11-30 but did not produce a result; `full.log`
  last changed at 19:05:48 UTC. Seed 45 was not started. No two-seed mean or
  avg@4 result is reported.
- **B15 extension:** all five metrics are tabulated above and the controller
  returned PASS. They remain an independent extension and do not complete B6
  acceptance.
- The main B6 follow-up has no terminal status or full-validation receipt.
  Independent reviewer sign-off, the complete seven-task audit, and immutable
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

The complete B15 extension used:

```bash
bash scripts/hpc/run_midterm_b15_extension.sh T1 --resume-smoke --execute
```

Its exact per-repeat generation/scoring commands, execution commits, and
environment are recorded in the external B15 `job.json` and `run_manifest.json`
files. MV-MATH strict scoring uses
`dual_track_opd.eval.score_mv_math` with `--mode strict`.

ReMI official exact scoring used all four replay files and the pinned label
sidecar (`RUN_DIR` is the full no-judge run directory):

```bash
python scripts/sft_rl/remi_reeval.py \
  --mode exact \
  --jsonl "$RUN_DIR/replay/remi.repeat_0.jsonl" \
  --jsonl "$RUN_DIR/replay/remi.repeat_1.jsonl" \
  --jsonl "$RUN_DIR/replay/remi.repeat_2.jsonl" \
  --jsonl "$RUN_DIR/replay/remi.repeat_3.jsonl" \
  --label-jsonl assets/remi_replay/raw_responses/qwen3vl8b_ReMI_test_len65536_maxtok1024_raw.jsonl \
  --aggregate-mean \
  --out "$RUN_DIR/remi_avg4.json"
```

The summary was refreshed through `dual_track_opd.eval.project_summary` with
this repository's `src` on `PYTHONPATH`. The old `normalized_exact_diagnostic`
was not used.

The truncation audit used the existing read-only utility once per benchmark:

```bash
python scripts/eval/audit_truncation.py \
  --cap <task-max-new-tokens> --json <four-repeat-sample-jsonl-files>
```

Raw outputs remain outside Git under:

```text
/inspire/hdd/global_user/mengweicheng-240108120092/lzy/eval_runs/midterm-matched-grpo-20261125
```

Relevant B6 subdirectories are `midterm_t1_grpo_full_final_b6_avg4` (merged v2),
`..._nojudge` (ReMI/ScienceQA/MindCube), and `..._judged`
(MMBench/MathVerse). B15 raw outputs are under `b15_extension/`; its controller
and worker receipts are under `b15_extension_jobs/T1_final_b15_20261130T124821Z_2952650`.
No dataset, checkpoint, replay JSONL, raw sample JSONL, or log is included in
this repository commit.
