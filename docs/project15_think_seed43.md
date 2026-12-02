# Project15 Think · seed 43

统一评测入口是 `scripts/eval/run_pinned_eval.sh --protocol project15-think-seed43`。每个模型单独运行一次，先完成中期 7 项，再完成补充的 8 项。目标模型使用 Think 模板和 Open-MOPD 提示词，逐请求发送 `seed=43` 和 `temperature=1.0`。默认模型上下文为 65,536 tokens。逐项预算由 [协议配置](../configs/eval/project15_think_seed43.yaml) 固定，单位是生成 tokens，包含推理和最终答案。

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
bash scripts/eval/run_pinned_eval.sh --protocol project15-think-seed43
```

为命令加 `EVAL_PLAN_ONLY=1` 可列出任务和分片。加 `EVAL_SMOKE=1` 可做小样本联调，结果写入独立的 `_smoke` 目录。正式结果使用完整分母，ReMI 的小样本联调也沿用完整分母，因此仅用于验证链路。

默认 `EVAL_TARGET_TP=1`。有判题任务时，7 卡运行生成副本、1 卡运行判题模型。目标模型需要更多显存时可设 `EVAL_TARGET_TP=2` 或 `4`，此时分别使用 6＋2 卡或 4＋4 卡。`EVAL_PORT` 和 `EVAL_JUDGE_PORT` 默认是 8000、8001。`EVAL_REQUEST_CONCURRENCY` 是每个生成工作进程的请求并发数，默认 64。推理启动后通过服务端 `/tokenize` 校验 Think 前缀。

## 断点续跑与结果

MindCube、VQAv2 和 MMVet 按样本分片。工作进程逐条记录成功的生成，兼容的续跑可跳过已有生成与已完成分片。使用原有 `EVAL_RUN_NAME`、同一输出目录、模型、资产、代码和协议重启。运行清单记录这些输入的标识，变化后需使用新的运行名。

程序每 30 秒记录 8 卡的 GPU 利用率。平均利用率持续低于 10% 时，15 分钟无进度会记日志，30 分钟无进度或持续低利用率达到 90 分钟会停止工作进程并保存进度。阈值用于在启智回收窗口前主动退出，由后续实例接着运行。GPU 采样来自当前实例的 `nvidia-smi`。

`run_manifest.json` 记录运行状态和分片进度。`pipeline.jsonl` 记录运行事件和 GPU 利用率。两阶段都通过样本覆盖检查后，`summary.csv` 和 `summary.json` 才汇总 15 项。`score` 保留任务原始量纲，`score_percent` 统一为百分制。`truncation_rate` 用服务返回的 `finish_reason=length` 计算。`hit_token_cap` 单独统计输出 token 数达到预算的样本，`missing_complete_answer_tag` 单独统计没有完整答案标签的样本。每个分片保留逐样本生成以及所用评分文件。

ScienceQA 先取最终答案，再提取合法选项；VQAv2 将最终短答案交给原生评分。MMBench 使用 CircularEval，ReMI 使用全量分母和严格提取，MV-MATH 保存严格主分和判题对照分。MMVet 使用原生提示和分值标准，判题端限制输出为合法分值并限制重试。各模型发布结果时应标记协议 `project15-think-seed43-v1`。
