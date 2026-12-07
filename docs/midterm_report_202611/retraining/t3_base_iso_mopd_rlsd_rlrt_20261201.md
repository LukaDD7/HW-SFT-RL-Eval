# Midterm training and B6 report — t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4

## Ownership and status

| Field | Value |
|---|---|
| Task / concrete arm | T3 / Base + ISO/MOPD + RLSD/RLRT / `t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4` |
| Paradigm and stage sequence | Base → ISO/MOPD parent → RLSD/RLRT hybrid |
| Matched comparison pair / comparability limits | T2 vs T3 under the [aligned RL recipe](../training_alignment.md). The parent checkpoints and the training mixtures both differ. |
| Issue / report PR | [#15](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/15) / pending |
| Owner / independent reviewer | Not recorded / pending independent review |
| Status | `review` |
| Report date / last updated | 2026-11-30 / 2026-12-01 |
| Summary conclusion | The reused MOPD stage completed at step 351 and the new hybrid RL stage at step 400. The auto-mode B6 report has four repeats for each task. MathVerse and MindCube have substantial truncation. Independent review is pending. |

## Arm decomposition and reuse

| Stage | Objective/algorithm | Parent checkpoint | New training or reuse | Output checkpoint |
|---|---|---|---|---|
| ISO → MOPD | Router-based multi-teacher on-policy distillation from the ISO student | `post-training/ISO_MOPD_training_router_20261108/iso_merge/models/iso_student` | Reuse the completed predecessor run for T3 | `<MOPD_RUN>/final_hf` at global step 351 |
| RLSD/RLRT | Single hybrid RL stage with group-relative advantages and RLSD/RLRT signals | `<MOPD_RUN>/final_hf` | New RL training | `<RL_RUN>/checkpoints/global_step_400/actor/huggingface` |

The resolved MOPD config identifies the ISO student as the initial checkpoint. The upstream ISO training split and checkpoint build recipe have yet to be independently reconciled. The T3 evaluation consumes the step-400 RL export. T2 starts from the base model and uses a different data mixture, so a T2/T3 comparison does not isolate the MOPD initialization.

## Training provenance

| Field | Value |
|---|---|
| Training backend | hybrid-rebuilt source commit `aca313b978de4fb3a509ddf1831bf61fe597a2eb` |
| HWEval backend | lmms-eval `v0.7.1`, commit `88b23e2bfa16a1edbc16e9e238ed82130b3a4f56` |
| Resolved config | `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261126-v3/t3_mopd_rstg15k/full.yaml` SHA-256 `69bd4c29eb127c57c658229162a11cc57f1e5146461906370dc2da7a5b2d783e` |
| Data and training audit | `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261126-v3/t3_mopd_rstg15k/actual_train_volume.json` |
| Hardware | 1 node, 8×H200, CUDA 13.2 compute group |
| Training settings | 400 global steps, rollout batch 256, 8 rollouts/prompt, 1 PPO epoch, seed 1, LR 1e-6, max prompt/response 4096 |
| Training volume | 102,400 prompt consumptions, 819,200 rollouts, 400 optimizer updates |
| Final checkpoint | `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261126-v3/t3_mopd_rstg15k/checkpoints/global_step_400/actor/huggingface` |
| Export validation | `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261126-v3/t3_mopd_rstg15k/export_validation.log` |
| Training logs | `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261126-v3/t3_mopd_rstg15k/full.log` |

The following paths are relative to the Huawei shared project root and require access to that filesystem.

| Path label | Directory |
|---|---|
| `<MOPD_DATA>` | `post-training/ISO_MOPD_training_router_20261108/iso_merge/opd/data/mopd_router_scoped_v1` |
| `<MOPD_RUN>` | `post-training/Open-MOPD/runs/mopd_router_3ep_quality_20261112_153849` |
| `<RL_PINNED>` | `huawei_post_training/rlsd_rlrt_runtime/data-pinned` |
| `<RL_BUILD>` | `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261126-v3` |
| `<RL_RUN>` | `<RL_BUILD>/t3_mopd_rstg15k` |

## Data and training-volume audit

### Reused MOPD stage

The three epoch configs and logs identify `mopd_router_scoped_v1` as the input. Its immutable local identity is `<MOPD_DATA>/manifest.json`, SHA-256 `c485720104c2a0914c1356fd2660b8e4a96c2299bd82f993d48ad31834cef6a7`. The run evidence identifies this local split. Equivalence to the candidate `lzy-vlm-lab-opd/MOPD-route-v2-train-15k` publication is unverified for this predecessor.

| Split in `<MOPD_DATA>` | Rows | SHA-256 | Use |
|---|---:|---|---|
| `train.parquet` | 15,000 | `f93562cbf7337d0500dde5ff4c2f89439affa24b697cdcadf44fa5c628b4ff4c` | Training |
| `validation.parquet` | 750 | `a24e851a680b94cc4af67ab8e6498ba53228fe36bebb258d8f83b874efb91004` | Validation |
| `test.parquet` | 750 | `538199d984694d904fe4e0a1143eddd220ab1bd75cc5ce85f49caafc89f33eb0` | Held out |

The manifest records 4,000 RLSD, 4,500 SCOPED, and 6,500 Vero teacher assignments in the train split. `routing_audit.jsonl` records individual sample IDs, source files, source rows, assignments, and split membership. The three Parquet files and routing audit match the manifest hashes.

| Raw → retained training rows | Sampler | Planned / completed epochs | Observed global steps | Prompt consumptions |
|---|---|---:|---:|---:|
| 15,000 → 15,000 after the 4,096-token prompt filter | Shuffle seed `20260912`, batch 128, `drop_last=True` | 3 / 3 | 351 | 44,928 |

Each epoch consumes `floor(15,000 / 128) × 128 = 14,976` examples, leaving 24 rows in the shuffled tail. The 44,928 figure counts repeated draws across epochs. Exact distinct draws across the three epochs were not independently counted. With one sample per prompt, 8 devices, a global actor minibatch of 32, a microbatch of 2 per device, and one PPO epoch, the actor configuration schedules four minibatch update attempts per global step, with two accumulation passes per minibatch. The completion receipt verifies 351 global steps. A per-minibatch successful optimizer-update count was not recovered.

Evidence lives in `<MOPD_RUN>/training/train.yaml` (SHA-256 `fb09af12230be26dffb237768211f463dd50e4cbc875bc77f6b9a0e7c4f34eb3`), `logs/train_epoch_{1,2,3}.log`, `training/training_complete.json`, and `export_receipt.json`. The per-epoch checkpoints are at steps 117, 234, and 351.

### Hybrid RL stage

T3 trained on `lzy-vlm-lab-opd/RL-RSTG-ZVP-train-15k` at `df005b52aead28acf57b05a1f30487a220d398bb`. The pinned manifest records 9,000 `the_cauldron` and 6,000 `mmfinereason` rows. The resolved config reads the 15,000-row training Parquet projected from `mopd_rstg15k.train.jsonl`. `MOPD-route-v2` contributes zero training rows to this RL stage.

| Record | Rows | SHA-256 |
|---|---:|---|
| `<RL_PINNED>/data_manifest.json` | | `1f4a2c26fb0b3c4703416153310c69a96df0edf0ef554520132e015b1aa523d3` |
| `<RL_PINNED>/mopd_rstg15k.train.jsonl` | 15,000 | `644a065a4d2e342f96e3e89e70fc345e3cf38aee4e72abe917667c0fd0616742` |
| `<RL_BUILD>/inputs.json` | | `597fad12457e550345449eee3dac68ce78a0de4745951443c51fbdd87151998d` |
| `<RL_BUILD>/mopd_rstg15k.parquet` | 15,000 | `6c662377cdab6d0b21845a0761a3532534b0f8226d16c16f82199d30da83f5ca` |
| `<RL_BUILD>/val.jsonl` | 607 | `7999e66178ed98735945eae24cd1e40e333f0d43504d70b8b19d8e93c9955f46` |

All 15,000 JSONL lines parse as records. The run retains 15,000 training rows after the 4,096-token prompt filter. The configured validation set comes from the predecessor MOPD validation split. It retained 607 of 750 rows after excluding 143 that matched the combined T2/T3 training pool by source ID, normalized question, or image-byte SHA-256. The RL training split was kept intact.

| Configured epochs / effective pass count | Rollout steps planned / actual | Prompts per step × rollouts per prompt | Actual prompt consumptions / distinct prompts / rollouts | Optimizer updates expected / actual |
|---|---:|---|---|---:|
| 3 / 6 full passes plus 52 batches | 400 / 400 | `256 × 8 = 2,048` trajectories | 102,400 / 15,000 / 819,200 | 400 / 400 |

`max_steps=400` governs the loop and the shuffled loader (seed 1) restarts on exhaustion. With `drop_last=True`, each full pass has `floor(15,000 / 256) = 58` batches and a 152-row tail. The actor uses one PPO epoch and a global effective batch of `256 × 8 = 2,048` trajectories, or 256 per device across 8 devices. The configured update microbatch is 1 and dynamic batching groups trajectories within the 8,192-token per-device budget, so the accumulation count can vary. The ledger confirms 400 real updates. See `<RL_RUN>/full.yaml`, `full.log` (loader and step budget at lines 359–364), and `actual_train_volume.json`. Training smoke, resume smoke, and full export validation are documented in `smoke.log`, `smoke_resume.log`, and `export_validation.log` under `<RL_RUN>`.

## Evaluation protocol

| Field | Value |
|---|---|
| Checkpoint | `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261126-v3/t3_mopd_rstg15k/checkpoints/global_step_400/actor/huggingface` |
| Protocol | `midterm7`, avg@4, seeds 42/43/44/45, temperature 1.0, thinking mode auto |
| Full B6 output roots | `huawei_post_training/rlsd_rlrt_runtime/eval/full/t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4`, `huawei_post_training/rlsd_rlrt_runtime/eval/full/t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4_nojudge`, `huawei_post_training/rlsd_rlrt_runtime/eval/full/t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4_judged` |
| v2 merged tasks | GQA, MMMU-Pro |
| v1 no-judge tasks | ReMI, ScienceQA, MindCube |
| v1 judged tasks | MMBench, MathVerse |
| ReMI contract | Strict exact scoring, 2,600 rows in each repeat. The no-judge root contains `remi_avg4.json`. |
| Judge model | `public/Open-MOPD/bseg-6bench-20260908/models/Qwen3-VL-32B-Instruct` |

## Seven-task B6 results

These archived results use `auto`. The current [T3 acceptance recipe](task_acceptance.md#4-run-smoke-and-then-the-seven-task-b6) uses `think`, and a four-repeat Think result remains open for this report.

All scores are percentages except the raw metric names. For MMBench, the source score is already on a 0–100 scale. Samples use completed/expected. Truncation uses count/rate per repeat.

| Benchmark | Metric | Seed 42 | Seed 43 | Seed 44 | Seed 45 | avg@4 | Samples per repeat | Truncation n/rate per repeat | Judge/scorer |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| MMMU-Pro | `mmmu_acc` | 58.96 | 56.82 | 58.21 | 58.03 | 58.01 | 1730/1730, 1730/1730, 1730/1730, 1730/1730 | 12/0.694%, 7/0.405%, 7/0.405%, 10/0.578% | deterministic MCQ tag-first |
| MMBench | `gpt_eval_score` | 85.57 | 85.31 | 85.57 | 85.57 | 85.50 | 4329/4329, 4329/4329, 4329/4329, 4329/4329 | 2/0.046%, 4/0.092%, 6/0.139%, 5/0.116% | LLM judge choice extraction |
| ReMI | `strict_exact_accuracy` | 46.23 | 46.73 | 45.69 | 47.27 | 46.48 | 2600/2600, 2600/2600, 2600/2600, 2600/2600 | 14/0.538%, 18/0.692%, 15/0.577%, 22/0.846% | strict exact full denominator |
| MathVerse | `gpt_eval_score` | 66.50 | 66.93 | 67.16 | 67.01 | 66.90 | 3940/3940, 3940/3940, 3940/3940, 3940/3940 | 964/24.467%, 947/24.036%, 966/24.518%, 933/23.680% | LLM-as-judge |
| GQA | `exact_match` | 61.39 | 61.41 | 61.52 | 61.29 | 61.40 | 12578/12578, 12578/12578, 12578/12578, 12578/12578 | 0/0.000%, 1/0.008%, 0/0.000%, 0/0.000% | deterministic exact/direct |
| ScienceQA | `exact_match` | 85.08 | 85.13 | 85.03 | 85.28 | 85.13 | 2017/2017, 2017/2017, 2017/2017, 2017/2017 | 146/7.238%, 144/7.139%, 147/7.288%, 138/6.842% | deterministic MCQ |
| MindCube | `overall_accuracy` | 30.93 | 30.54 | 30.76 | 30.51 | 30.68 | 21154/21154, 21154/21154, 21154/21154, 21154/21154 | 2770/13.094%, 2742/12.962%, 2824/13.350%, 2829/13.373% | deterministic task scorer |

Smoke results are excluded from the table. The run manifests report `validity_issues: []`. MathVerse truncation is 23.68–24.52% and MindCube truncation is 12.96–13.37% across repeats, which limits cross-arm interpretation. Raw outputs and metric files are indexed in `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261128-v7/issue_outputs/t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4_b6_results.json`, and the per-repeat table is `huawei_post_training/rlsd_rlrt_runtime/rebuilt/rebuilt-20261128-v7/issue_outputs/t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4_b6_per_repeat.csv`.

T3 GQA was reused from the verified four-repeat run `huawei_post_training/rlsd_rlrt_runtime/eval/full/t3_mopd_rstg15k_rebuilt_20261128_v6_auto_midterm7_avg4_v2a` and is explicitly recorded in the run manifest.

### Interpretation limits

T3 uses a rebuilt hybrid verifier and a locally reconstructed runtime. Its scores should be interpreted as reproduction results under this runtime. The MOPD parent is the local four-shard export identified in the RL build inputs. Checkpoint equivalence to the separately published model and the upstream ISO data lineage are pending verification.

## Independent review and handoff

- [x] Training smoke, full run, export, and B6 validity evidence saved.
- [x] Seven benchmarks have four repeats and truncation evidence.
- [x] ReMI has 2,600 rows per repeat and strict exact full-denominator scoring.
- [ ] Independent reviewer sign-off, including access to the shared paths and verification of upstream ISO lineage.
- [ ] Report PR opened and merged into `docs/midterm-report-202611`.
