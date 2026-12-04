# Project15 Think · seed 43

统一评测入口是 `scripts/eval/run_pinned_eval.sh`。最新 `main` 中，不传 `--protocol`、`--think-mode` 或 `--stage` 即默认选择 `project15-think-seed43` 的中期七项，不启动补充阶段。每项只生成一次；不要再传 avg@4 或 seeds 42–45 的历史参数。只有显式重复传入 `--stage b6 --stage complement` 才运行全部 15 项，只传 `--stage complement` 则运行八项补充任务。目标模型使用 Think 模板和 Open-MOPD 提示词，逐请求发送 `seed=43` 和 `temperature=1.0`。默认模型上下文为 65,536 tokens。逐项预算由 [协议配置](../configs/eval/project15_think_seed43.yaml) 固定，单位是生成 tokens，包含推理和最终答案。

目标模型服务显式使用 `--generation-config auto`，与旧评测入口一致，不在请求中覆盖 `top_k/top_p`，而是继承 checkpoint 的 `generation_config.json`。运行清单记录配置来源和继承到的 `top_k/top_p`，不能用 vLLM 的中性默认值替换模型默认值。

| 阶段 | Benchmark | `max_new_tokens` |
| --- | --- | ---: |
| 中期 | MMMU-Pro | 32,768 |
| 中期 | MMBench | 16,384 |
| 中期 | ReMI | 32,768 |
| 中期 | MathVerse | 16,384 |
| 中期 | GQA | 16,384 |
| 中期 | ScienceQA | 4,096 |
| 中期 | MindCube | 8,192 |
| 补充 | DynaMath | 32,768 |
| 补充 | ViewSpatial-Bench | 16,384 |
| 补充 | VQAv2 | 1,024 |
| 补充 | MV-MATH | 32,768 |
| 补充 | MathVista | 16,384 |
| 补充 | MMSI-Bench | 16,384 |
| 补充 | BLINK | 8,192 |
| 补充 | MMVet | 8,192 |

## 启动

在同一台 8×H200 的启智实例上运行。使用 [固定版本的评测环境](../environment/KEY_VERSIONS.md) 和完整 CUDA 工具链。数据从 `HW-PostTraining-Bench/assets` 读取，其中 `hf_cache` 提供 MMBench 和 MathVerse 的固定快照等缓存。结果目录应位于实例回收后仍可访问的持久化存储上。

```bash
export HW_EVAL_ENV=/path/to/eval-env
export EVAL_CUDA_TOOLCHAIN=/path/to/cuda-13.2
export EVAL_CKPT=/path/to/target-hf-checkpoint
export HW_JUDGE_MODEL=/path/to/Qwen3-VL-32B-Instruct
export DTOPD_ASSET_ROOT=/path/to/HW-PostTraining-Bench/assets
export DTOPD_EVAL_ROOT=/path/to/persistent/eval-runs
export EVAL_RUN_NAME=my_model_project15_seed43
bash scripts/eval/run_pinned_eval.sh
```

为命令加 `EVAL_PLAN_ONLY=1` 可列出所选任务和分片，正式运行前必须看到七项、48 个分片、seed 43、`repeat_count=1` 和 `temperature=1.0`。加 `EVAL_SMOKE=1` 可做七项小样本联调，结果写入独立的 `_smoke` 目录。先用真实 smoke 输出检查服务和评分，再使用相同输入、不带 `EVAL_SMOKE` 的命令运行完整七项。ReMI 的小样本联调只生成 8 行，即使评分函数名为 full-denominator 也不能把它当成 2,600 行正式结果，smoke 仅用于验证链路。只有所选阶段存在时，预检才要求其数据资产。默认协议要求 Think，请勿从环境继承 `EVAL_THINK_MODE=auto`、`SFT_RL_THINK_MODE=auto` 或其他模式；复现历史协议时才显式选择旧模式和旧协议。

## 8 卡调度

每个阶段先用全部 8 张 H200 运行目标模型。生成工作按样本数和 token 预算优先安排较长的分片，最多同时运行 4 个工作进程。每个生成进程默认并发 128 个请求（`EVAL_REQUEST_CONCURRENCY`），按需准备图片和请求，目标模型由两个 API 进程分担请求预处理。服务启动后通过 `/tokenize` 校验 Think 前缀。

完成本阶段生成后释放目标模型，把全部 8 张卡交给判题模型。MMBench 按完整 CircularEval 旋转组并发判题，MathVerse、MathVista、MMVet 和 MV-MATH 按样本并发，保留各自的评分与聚合规则。每个判题工作进程默认并发 64 个样本或旋转组（`EVAL_JUDGE_CONCURRENCY`）。中期阶段判题完成后才启动补充阶段。

`EVAL_TARGET_TP` 和 `EVAL_JUDGE_TP` 均默认为 1，即每个阶段的当前服务运行 8 个推理副本。需要更多单副本显存时可独立设为 2 或 4，分别使用 4 个或 2 个副本。`EVAL_PORT` 和 `EVAL_JUDGE_PORT` 默认是 8000 和 8001。

## 断点续跑与结果

MindCube、VQAv2 和 MMVet 按样本分片。工作进程逐条记录成功的生成，判题阶段直接读取本阶段的生成记录。使用原有 `EVAL_RUN_NAME`、同一输出目录、模型、资产、代码和协议重启，可跳过已经完成的生成或评分。运行清单记录这些输入的标识，变化后需使用新的运行名。

`run_manifest.json` 记录运行状态、所选阶段和分片进度。`pipeline.jsonl` 记录运行事件、阶段和副本分配。所选阶段都通过样本覆盖检查后，`summary.csv` 和 `summary.json` 才汇总七项（默认全阶段时为 15 项）。`score` 保留任务原始量纲，`score_percent` 统一为百分制。`truncation_rate` 用服务返回的 `finish_reason=length` 计算。`hit_token_cap` 单独统计输出 token 数达到预算的样本，`missing_complete_answer_tag` 单独统计没有完整答案标签的样本。每个分片保留逐样本生成以及所用评分文件。

ScienceQA 先取最终答案，再提取合法选项；VQAv2 将最终短答案交给原生评分。MMBench 使用 CircularEval；判题重试耗尽或回复无法提取时必须中止，不能把失败当作普通零分进入汇总。ReMI 使用全量分母和严格提取，MV-MATH 保存严格主分和判题对照分。MMVet 使用原生提示和分值标准，判题端限制输出为合法分值并限制重试。各模型发布结果时应标记协议 `project15-think-seed43-v1`。
