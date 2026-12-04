# HW-SFT-RL Eval

Lightweight, reproducible evaluation stack for the HW SFT/RL project.

This repository contains only protocol definitions, scoring code, runner scripts,
tests, audits, and agent collaboration rules. Model checkpoints, benchmark
datasets, ReMI replay sources, and raw outputs are intentionally external and
are managed as Hugging Face assets.

## 中期 T1 / T2 / T3 结果

2026 年 12 月 1 日汇总。T1 为 RL-only（Base + GRPO），T2 为 Base + RLSD/RLRT，T3 为 Base → ISO/MOPD → RLSD/RLRT。**两表均为历史 `auto` 结果，不符合当前 Think seed 43 单次验收口径，不得与当前结果直接比较。** T1 当前结果见 [midterm 报告](https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/docs/midterm-report-202611/docs/midterm_report_202611/t1_grpo_think_seed43_results.md)；T2/T3 必须按下方无协议参数默认命令重跑后才能进行同口径比较。

- 综合 AVG 选 MMMU-Pro、MMBench，数学 AVG 选 ReMI、MathVerse，VQA AVG 选 GQA、MindCube。组内 benchmark 等权，三项综合 AVG 等权平均三个组均分。
- 百分点差为 T3 − T1，相对提升为分差 ÷ T1 × 100%。所有均分和差值均按源分数计算，再显示两位小数。

### Seed 43（单轮）

| 指标 | MMMU-Pro | MMBench | 综合 AVG | ReMI | DynaMath | MathVerse | 数学 AVG | ViewSpatial-Bench | GQA | MindCube | VQA AVG | 三项综合 AVG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 得分 | 49.88 | 83.42 | 66.65 | 28.62 |  | 54.39 | 41.50 |  | 61.31 | 34.60 | 47.95 | 52.04 |
| T2 得分 | 46.07 | 85.40 | 65.73 | 32.85 |  | 55.69 | 44.27 |  | 61.81 | 32.05 | 46.93 | 52.31 |
| T3 得分 | 56.82 | 85.31 | 71.07 | 46.73 |  | 66.93 | 56.83 |  | 61.41 | 30.54 | 45.98 | 57.96 |
| T3 − T1（百分点） | +6.94 | +1.89 | +4.41 | +18.12 |  | +12.54 | +15.33 |  | +0.10 | −4.06 | −1.98 | +5.92 |
| T3 对 T1 相对提升 | +13.90% | +2.27% | +6.62% | +63.31% |  | +23.05% | +36.93% |  | +0.17% | −11.74% | −4.13% | +11.38% |

### Avg@4（seed 42–45）

| 指标 | MMMU-Pro | MMBench | 综合 AVG | ReMI | DynaMath | MathVerse | 数学 AVG | ViewSpatial-Bench | GQA | MindCube | VQA AVG | 三项综合 AVG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 得分 | 50.81 | 83.31 | 67.06 | 28.29 |  | 54.14 | 41.22 |  | 61.30 |  |  |  |
| T2 得分 | 46.00 | 85.33 | 65.66 | 32.70 |  | 55.57 | 44.14 |  | 61.75 | 32.09 | 46.92 | 52.24 |
| T3 得分 | 58.01 | 85.50 | 71.75 | 46.48 |  | 66.90 | 56.69 |  | 61.40 | 30.68 | 46.04 | 58.16 |
| T3 − T1（百分点） | +7.20 | +2.19 | +4.69 | +18.19 |  | +12.75 | +15.47 |  | +0.10 |  |  |  |
| T3 对 T1 相对提升 | +14.16% | +2.63% | +7.00% | +64.31% |  | +23.56% | +37.54% |  | +0.16% |  |  |  |

- T1 MindCube 已完成 seed 42、43，四轮均分待补齐，因此 T1 的 MindCube、VQA AVG、三项综合 AVG 及其差值留空。T2 和 T3 的 MindCube 四轮成绩已齐。DynaMath 和 ViewSpatial-Bench 暂无同口径成绩。
- T2 的 seed 43 和 avg@4 取自 11 月 30 日评测包 `issue_outputs.tar.gz` 中的 `t2_base_mix30k_rebuilt_20261128_v7_auto_midterm7_avg4_b6_per_repeat.csv`，并与 `b6_score_matrix.json` 核对。
- MathVerse 的 avg@4 生成触顶率为 T1 **0.22%**、T2 **46.88%**、T3 **24.18%**。T2 的 MMMU-Pro 触顶率为 **25.59%**。触顶较多的项目仍待结合原始输出复核。原始汇总中的 ScienceQA 单项成绩见来源报告。[中期评测来源](<https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/99237d08eed33b937b54571560226615f97a98bc/docs/midterm_report_202611/t1_t3_midterm_comparison.md>) · [T1 逐 seed 成绩](<https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/d7eb44604f8a0c81f652403116f82d1b5045b4be/docs/midterm_report_202611/t1_grpo_per_seed_results.csv>)

## Scope

**Included**

- `dual_track_opd.eval` scheduler and scorers
- Project15 / B-segment v1, v1-aligned, offline, and v2 task configurations
- `lmms-eval` task overrides under `eval_tasks/`
- ReMI strict full-denominator rescoring
- MV-MATH official-compatible and strict completed-answer scoring
- Truncation and protocol audit documents
- Reproducibility tests and CI

**Not included**

- Model weights or checkpoints
- Dataset snapshots, parquet files, or ReMI replay JSONL
- Raw evaluation outputs, logs, caches, or tarballs
- Training code

## Install

Use Python 3.12.

```bash
python -m pip install -e ".[dev]"
pytest -q
```

The evaluation runtime also requires a pinned `lmms-eval` checkout. See
[environment/KEY_VERSIONS.md](environment/KEY_VERSIONS.md).

## Quick protocol map

| Protocol | Use case | Entry point |
|---|---|---|
| Project15 Think seed43 (default) | Seven-task B6, Think, one generation at temperature 1.0, seed 43, checkpoint top-k/top-p defaults | `scripts/eval/run_pinned_eval.sh` |
| Historical midterm B6-mixed avg@4 | Same seven tasks under the old protocol, four sampled generations at seeds 42–45 | `scripts/eval/run_pinned_eval.sh --protocol b6-mixed` |
| Historical Project15 avg@4 | 15-task v1/offline suite, four sampled generations | `scripts/eval/run_pinned_eval.sh --protocol project15` |
| Historical Project15 complement avg@4 | Run the six Project15 tasks not covered by midterm B6: VQAv2, MV-MATH, MMSI-Bench, BLINK, MathVista, MMVet | `scripts/eval/run_pinned_eval.sh --protocol project15-complement` |
| Historical Project15 extension avg@4 | MMSI-Bench, BLINK, MV-MATH, MathVista and MMVet in Think mode | `scripts/eval/run_pinned_eval.sh --protocol project15-extension` |
| All 15 Think seed43 | Explicitly select both stages; one generation per task | `scripts/eval/run_pinned_eval.sh --stage b6 --stage complement` |
| ReMI strict | Full 2,600-row denominator, task-aware extraction | `scripts/sft_rl/remi_reeval.py --mode exact` |
| MV-MATH strict | Completed-answer gate over judge sidecar | `python -m dual_track_opd.eval.score_mv_math --mode strict` |

Use `scripts/eval/run_pinned_eval.sh` as the only user-facing evaluation
entrypoint. The underlying v1/v2 runners remain internal implementation
details.

Sync forks from upstream `main` to receive the shared agent rules and runner.
The canonical entrypoint defaults to seven-task B6 in Think mode. Agents in a
separate training repository can use the same runner by setting `HW_EVAL_ROOT`
to a synced HWEval checkout and `EVAL_CKPT` to the exported checkpoint. In that
repository's `AGENTS.md`, direct evaluation requests to this checkout's
`AGENTS.md` and evaluation skill. [Agent instructions](AGENTS.md)

For a new team evaluation on eight H200s, use the [Project15 Think seed 43 protocol](docs/project15_think_seed43.md).
The no-argument default is exactly `--protocol project15-think-seed43
--think-mode think --stage b6`: seven tasks, seed 43, one generation at
temperature 1.0, `generation_config=auto`, and checkpoint top-k/top-p defaults.
Do not pass avg@4 or seeds 42–45 for this protocol. Configure the required paths,
then run smoke and full:

```bash
export EVAL_CKPT=/path/to/immutable/checkpoint
export EVAL_RUN_NAME=my_model_think_seed43
export HW_EVAL_ENV=/path/to/env
export HW_JUDGE_MODEL=/path/to/Qwen3-VL-32B-Instruct
export DTOPD_ASSET_ROOT=/path/to/benchmark/assets
export DTOPD_EVAL_ROOT=/path/to/external/results
EVAL_PLAN_ONLY=1 bash scripts/eval/run_pinned_eval.sh
EVAL_SMOKE=1 bash scripts/eval/run_pinned_eval.sh
# Inspect the real smoke outputs and scorer/judge logs first.
bash scripts/eval/run_pinned_eval.sh
```

The plan must show seven benchmarks, 48 shards, seed 43, `repeat_count=1`, and
`temperature=1.0`. An inherited non-Think `EVAL_THINK_MODE` or
`SFT_RL_THINK_MODE` is rejected rather than silently changing the protocol.

The historical avg@4 protocols use `repeat_count=4` and `sampling_temperature=1.0`.
The reported primary value is the mean of four independent repeat metrics. This
is an engineering avg@4 protocol, not pass@4.

On an eight-GPU node, B6-mixed uses eight vLLM generation replicas for v2
and seven generation replicas plus one judge GPU for v1. Select an allocated
subset with `EVAL_GPU_IDS` when sharing a node. Give each simultaneous run
distinct devices and service ports. [GPU profiles](docs/pinned_eval_protocols_20260916.md#single-node-gpu-profiles)

`project15-complement` is an explicit compute-saving protocol. It runs the six
Project15 tasks that are not in midterm B6-mixed. Use the same checkpoint and protocol
generation as the existing B6-mixed run, then combine the two result sets in a
report. It does not silently import or rewrite an old B6 run; the user must
select the matching B6 run and keep task-version/scoring labels explicit.

Project15 supports the same `--think-mode think` and `--think-mode no-think`
comparison arms as B6. For compute reuse, pair a B6 mode-specific run with
`project15-complement --think-mode <mode>` using the same mode and a distinct
Project15 run name. `auto` remains the historical native-prompt protocol and
must not be mixed with explicit think/no-think comparisons.

### Historical avg@4 prompt modes

The historical B6-mixed adapter supports three prompt modes with the same avg@4
aggregation. These are not the current Project15 Think seed-43 default.

| Mode | Prompt |
|---|---|
| `auto` | Native benchmark prompts. |
| `think` (formal B6 and B15 default) | Open-MOPD training instruction and assistant `<think>\n` prefill. |
| `no-think` | Explicit direct-answer instruction, no thinking prefill. |

Output budgets are identical in all three modes and come from the benchmark
configuration, with no Think-specific override:

| Benchmarks | `max_new_tokens` |
|---|---:|
| MMMU-Pro, ReMI | **16384** |
| MMBench, GQA | **8192** |
| MathVerse | **4096** |
| ScienceQA, MindCube | **1024** |

The OpenAI adapter preserves these values in the actual API payload after the
pinned lmms backend's historical 4096-token clamp, including in `auto` mode.
The total server context remains 65536 tokens, including image/prompt tokens.

With the environment and asset paths configured as described in
[environment/KEY_VERSIONS.md](environment/KEY_VERSIONS.md), reproduce historical
B6-mixed avg@4 by explicitly selecting its protocol. Historical B6-mixed and
Project15 extension runs default to `think` within those protocols:

```bash
EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_model_think_avg4 \
  bash scripts/eval/run_pinned_eval.sh --protocol b6-mixed
```

`EVAL_THINK_MODE` (or `SFT_RL_THINK_MODE`) provides the same selection when no
CLI mode is specified. All modes retain four repeats at temperature 1.0 with
configured seeds 42, 43, 44, and 45, followed by the upstream mean aggregation.
Use new run names for the shared budgets; do not resume old single-generation
or differently budgeted outputs. Manifests record resolved budgets and replay
rows record generation settings; resume rejects mismatches or missing settings.

Think requests use this exact system instruction on all seven benchmarks:

```text
Explain your reasoning inside <think>...</think>, then give the final answer inside <answer>...</answer>. Any request in the question for a short or direct response applies to the final answer only. Keep the reasoning proportional to the question; simple questions need only brief reasoning.
```

DynaMath additionally requests `Put the final mathematical result in \boxed{}
inside the answer section.` Known direct-answer task footers are adjusted to
apply to the final answer only. Each explicit mode generates a separate server
chat template, verifies its rendered prompt before evaluation, and records the
prompt protocol for safe resume. Use `--think-mode auto` to reproduce a
historical native-prompt run.

Detailed protocol rules are in [docs/remi_mv_math_protocol_20260913.md](docs/remi_mv_math_protocol_20260913.md)
and [docs/eval_protocol_v2_20260904.md](docs/eval_protocol_v2_20260904.md).

Project15 Think scoring reads the final complete `<answer>...</answer>` block
for GQA, ViewSpatial, MMMU-Pro, ScienceQA, BLINK, MindCube, and MMSI-Bench.
DynaMath's native verifier receives the reply with earlier answer blocks
removed. Both Project15 runners keep the original sample replies for audit.
See [the extraction and comparability notes](docs/eval_protocol_v2_20260904.md#project15-think-answer-scoring).

## External assets

Use the manifests under `manifests/` to bind this repository to model and data
assets. Keep large artifacts on Hugging Face, not in Git.

Recommended layout:

- Models: one Hugging Face model repository per checkpoint
- Data/replay: one Hugging Face dataset repository for eval assets
- Results: one Hugging Face dataset repository per result release

See [assets/README.md](assets/README.md).

## Agent collaboration

Agents working in this repository must follow [AGENTS.md](AGENTS.md).
Long-running tasks must use the persistent planning skill under
`.agents/skills/planning-with-files/` and the evaluation-specific skill under
`.agents/skills/hw-eval-operations/`.

## Safety

Never commit secrets, tokens, `.env` files, model weights, datasets, raw
benchmark outputs, caches, or generated tarballs.
