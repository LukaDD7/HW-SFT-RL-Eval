# HW-SFT-RL Eval

Lightweight, reproducible evaluation stack for the HW SFT/RL project.

This repository contains only protocol definitions, scoring code, runner scripts,
tests, audits, and agent collaboration rules. Model checkpoints, benchmark
datasets, ReMI replay sources, and raw outputs are intentionally external and
are managed as Hugging Face assets.

## 中期 T1 / T3 结果

2026 年 12 月 1 日汇总。T1 为 RL-only（Base + GRPO），T3 为 Base → ISO/MOPD → RLSD/RLRT。得分为百分制，评测采用 `auto` avg@4（seed 42–45）。

### PPT 横表

| 指标 | MMMU-Pro | MMBench | 综合 AVG | ReMI | DynaMath | MathVerse | 数学 AVG | ViewSpatial-Bench | GQA | Science-QA | MindCube（seed 42/43） | VQA AVG | 三项综合 AVG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 得分 | 50.81 | 83.31 | 67.06 | 28.29 |  | 54.14 | 41.22 |  | 61.30 | 93.96 | 34.63 | 77.63 | 61.97 |
| T3 得分 | 58.01 | 85.50 | 71.75 | 46.48 |  | 66.90 | 56.69 |  | 61.40 | 85.13 | 30.73 | 73.26 | 67.24 |
| 绝对差（百分点） | +7.20 | +2.19 | +4.69 | +18.19 |  | +12.75 | +15.47 |  | +0.10 | −8.84 | −3.89 | −4.37 | +5.27 |
| 相对提升 | +14.16% | +2.63% | +7.00% | +64.31% |  | +23.56% | +37.54% |  | +0.16% | −9.41% | −11.24% | −5.63% | +8.50% |

### 逐项对照

| Benchmark / 组均分 | T1 得分 | T3 得分 | 绝对差（百分点） | 相对提升 |
| --- | ---: | ---: | ---: | ---: |
| MMMU-Pro | 50.81 | 58.01 | +7.20 | +14.16% |
| MMBench | 83.31 | 85.50 | +2.19 | +2.63% |
| 综合 AVG | 67.06 | 71.75 | +4.69 | +7.00% |
| ReMI | 28.29 | 46.48 | +18.19 | +64.31% |
| DynaMath |  |  |  |  |
| MathVerse | 54.14 | 66.90 | +12.75 | +23.56% |
| 数学 AVG | 41.22 | 56.69 | +15.47 | +37.54% |
| ViewSpatial-Bench |  |  |  |  |
| GQA | 61.30 | 61.40 | +0.10 | +0.16% |
| Science-QA | 93.96 | 85.13 | −8.84 | −9.41% |
| MindCube（seed 42/43） | 34.63 | 30.73 | −3.89 | −11.24% |
| VQA AVG | 77.63 | 73.26 | −4.37 | −5.63% |
| 三项综合 AVG | 61.97 | 67.24 | +5.27 | +8.50% |

- MindCube 取双方已完成的 seed 42、43 的均值。T3 的完整 avg@4 为 **30.68**，T1 的 seed 44、45 成绩仍待补齐。VQA AVG 使用 GQA 和 Science-QA。
- 数学 AVG 使用 ReMI 和 MathVerse，综合 AVG 使用 MMMU-Pro 和 MMBench。三项综合 AVG 等权平均上述三组均分。差值用 T3 减 T1，相对提升用差值除以 T1。各项先按源分数计算，再显示两位小数。空白表示暂无同口径成绩。
- MathVerse 的生成触顶率为 T1 **0.22%**、T3 **24.18%**，仍待结合原始输出复核。[中期评测来源](<https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/99237d08eed33b937b54571560226615f97a98bc/docs/midterm_report_202611/t1_t3_midterm_comparison.md>) · [T1 逐 seed 成绩](<https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/d7eb44604f8a0c81f652403116f82d1b5045b4be/docs/midterm_report_202611/t1_grpo_per_seed_results.csv>)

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
| B6-mixed avg@4 | v2 GQA/DynaMath/ViewSpatial/MMMU-Pro + v1 ReMI/MMBench, four sampled generations | `scripts/eval/run_pinned_eval.sh --protocol b6-mixed` |
| Project15 avg@4 | 15-task v1/offline suite, four sampled generations | `scripts/eval/run_pinned_eval.sh --protocol project15` |
| Project15 complement avg@4 | Run only the nine Project15 tasks not covered by B6-mixed; use after a matching B6-mixed run to avoid duplicate generation | `scripts/eval/run_pinned_eval.sh --protocol project15-complement` |
| ReMI strict | Full 2,600-row denominator, task-aware extraction | `scripts/sft_rl/remi_reeval.py --mode exact` |
| MV-MATH strict | Completed-answer gate over judge sidecar | `python -m dual_track_opd.eval.score_mv_math --mode strict` |

Use `scripts/eval/run_pinned_eval.sh` as the only user-facing evaluation
entrypoint. The underlying v1/v2 runners remain internal implementation
details.

Both canonical protocols use `repeat_count=4` and `sampling_temperature=1.0`.
The reported primary value is the mean of four independent repeat metrics. This
is an engineering avg@4 protocol, not pass@4.

B6-mixed runs the v2 stage on two GPUs by default. It launches two vLLM eval
servers: GQA+DynaMath on `EVAL_GPU` and ViewSpatial+MMMU-Pro on
`EVAL_JUDGE_GPU`; after both shards finish, their outputs are merged into the
canonical run directory and the judge stage begins. Set `EVAL_V2_PARALLEL=0`
to preserve the historical one-server behavior. When think and no-think runs
share a four-GPU instance, assign each mode two GPUs and distinct port pairs.

`project15-complement` is an explicit compute-saving protocol. It runs the nine
Project15 tasks that are not in B6-mixed. Use the same checkpoint and protocol
generation as the existing B6-mixed run, then combine the two result sets in a
report. It does not silently import or rewrite an old B6 run; the user must
select the matching B6 run and keep task-version/scoring labels explicit.

Project15 supports the same `--think-mode think` and `--think-mode no-think`
comparison arms as B6. For compute reuse, pair a B6 mode-specific run with
`project15-complement --think-mode <mode>` using the same mode and a distinct
Project15 run name. `auto` remains the historical native-prompt protocol and
must not be mixed with explicit think/no-think comparisons.

### Optional B6 thinking prompt

The B6 adapter supports three modes without changing the upstream scorers or
avg@4 aggregation:

| Mode | Prompt |
|---|---|
| `auto` (default) | Native benchmark prompts; reasoning may occur naturally. |
| `think` | Open-MOPD training instruction and assistant `<think>\n` prefill. |
| `no-think` | Explicit direct-answer instruction, no thinking prefill. |

Output budgets are identical in all three modes and come from the benchmark
configuration, with no Think-specific override:

| Benchmarks | `max_new_tokens` |
|---|---:|
| MMMU-Pro, DynaMath, ReMI | **16384** |
| MMBench, ViewSpatial, GQA | **8192** |

The OpenAI adapter preserves these values in the actual API payload after the
pinned lmms backend's historical 4096-token clamp, including in `auto` mode.
The total server context remains 65536 tokens, including image/prompt tokens.

With the environment and asset paths configured as described in
[environment/KEY_VERSIONS.md](environment/KEY_VERSIONS.md), select a mode through
the canonical entrypoint:

```bash
EVAL_CKPT=/path/to/model EVAL_RUN_NAME=my_model_think_avg4 \
  bash scripts/eval/run_pinned_eval.sh --protocol b6-mixed --think-mode think
```

`EVAL_THINK_MODE` (or `SFT_RL_THINK_MODE`) provides the same selection when no
CLI mode is specified. All modes retain four repeats at temperature 1.0 with
configured seeds 42, 43, 44, and 45, followed by the upstream mean aggregation.
Use new run names for the shared budgets; do not resume old single-generation
or differently budgeted outputs. Manifests record resolved budgets and replay
rows record generation settings; resume rejects mismatches or missing settings.

Think requests use this exact system instruction on all six benchmarks:

```text
Explain your reasoning inside <think>...</think>, then give the final answer inside <answer>...</answer>. Any request in the question for a short or direct response applies to the final answer only. Keep the reasoning proportional to the question; simple questions need only brief reasoning.
```

DynaMath additionally requests `Put the final mathematical result in \boxed{}
inside the answer section.` Known direct-answer task footers are adjusted to
apply to the final answer only. Each explicit mode generates a separate server
chat template, verifies its rendered prompt before evaluation, and records the
prompt protocol for safe resume. Project15 retains native prompts (`auto`).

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
