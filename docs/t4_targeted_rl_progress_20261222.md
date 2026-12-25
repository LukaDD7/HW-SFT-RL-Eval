# T4 后续 DAPO 训练与 B6 评测结果（2026-12-22）

基于交付的 T4（ISO + MOPD）权重，DAPO 已完成 **300/300 步**，最终 B6 的 **48/48 分片**均通过校验。相对 T1 GRPO，数学提升 **10.69 个百分点**，达到目标。综合提升 **5.93 个百分点**，仍低于 10 个百分点的目标。

## 数据策略

重新构建 15,000 道针对数学和综合能力的训练题，并额外留出 600 道独立验证题。

| 数据来源 | 数学 | 综合 | 训练合计 |
| --- | ---: | ---: | ---: |
| ViRL39K | 6,400 | 4,600 | 11,000 |
| 原 T3 RL-RSTG-ZVP-train-15k | 1,600 | 2,400 | 4,000 |
| **合计** | **8,000** | **7,000** | **15,000** |

- 数学重点覆盖几何、非几何数学、代数、算术、统计和定量图表。综合重点覆盖科学、广义 STEM、社科、抽象逻辑、表格图解、空间关系和文档 OCR。
- ViRL39K 优先选取公开 7B pass rate 为 12.5%–87.5% 的混合难度题，不足部分补入 32B pass rate 满足 0.125 ≤ p < 1.0 的题。采用固定哈希 seed 20261218，核验可判分答案，并对 MathVerse、ReMI、MMMU-Pro、MMBench 开展题干和图像近重复排查。
- 验证集含数学 320 道、综合 280 道。实际 T4 processor 的 4,096-token prompt 过滤保留全部 15,600 道训练和验证题。

完整子类配额、构建命令及固定数据版本见 [数据与训练方案](t4_targeted_rl.md)。[ViRL39K](https://huggingface.co/datasets/TIGER-Lab/ViRL39K/tree/812ec617dea4bc8a4e751663b88e4ebb7de4d00e) · [T3 RL 固定发布版](https://huggingface.co/datasets/lzy-vlm-lab-opd/RL-RSTG-ZVP-train-15k/tree/df005b52aead28acf57b05a1f30487a220d398bb)

## 训练方法

采用 veRL 0.9.0 的 DAPO 组件，使用二元可验证奖励和完整 `<answer>` 格式约束，动态过滤同组全对或全错的样本并补齐更新批次。每步 64 组 × 8 rollouts，学习率 1e-6，warmup 10 步，token-mean loss，非对称 clip 0.20 / 0.28，prompt / response 上限分别为 4,096 / 8,192 tokens。从 step 75 恢复后，在 step 100、150、200、250、300 保存和验证，滚动保留最近可续跑状态和最佳验证权重。 [训练配置](../configs/training/t4_targeted_rl.yaml) · [DAPO](https://arxiv.org/abs/2503.14476)

## 验证曲线

![T4 DAPO 独立验证奖励与答案格式通过率](figures/t4_targeted_rl_val_20261222.png)

| Optimizer step | 数学 (%) | 综合 (%) | 两类等权均值 (%) | 格式通过率 (%) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 77.81 | 72.14 | 74.98 | 95.50 |
| 10 | 77.19 | 74.29 | 75.74 | 95.33 |
| 25 | 78.44 | 74.29 | 76.36 | 97.50 |
| 40 | 81.25 | 75.00 | 78.12 | 98.00 |
| 50 | 80.00 | 73.21 | 76.61 | 98.17 |
| 75 | 80.00 | 76.43 | 78.21 | 99.17 |
| **100** | **81.56** | **75.00** | **78.28** | **98.83** |
| 150 | 77.81 | 76.79 | 77.30 | 98.00 |
| 200 | 46.25 | 62.50 | 54.38 | 62.50 |
| 250 | 12.50 | 33.21 | 22.86 | 25.50 |
| 300 | 1.25 | 20.36 | 10.80 | 12.17 |

11 个验证点均使用相同的 600 道留出题和单次 greedy 生成。按类别记录的奖励、格式通过数与完整验证记录交叉核验。恢复过程中 step 25 和 75 有复测，图表采用同一步最后一份完整验证。均值对两类等权计算，格式通过率以全部 600 题为分母。

Step 100 的等权验证均值最高，比 T4 起点提高 3.30 个百分点。验证奖励和完整答案格式通过率从 step 200 起同步下降。训练结束后按留出集等权奖励选定 step 100，并复用该权重已通过校验的 B6 结果。

## B6 正式评测

对照 T1（Base → GRPO，step 400，T1/T5/T6 中最强的方案）及原 T4（ISO + MOPD，step 351）。T4 成绩取 12 月 5 日发布的完整七项 B6 交付报告。数学和综合均分按所属两个基准等权计算，验收增幅使用未舍入的 T1 和 DAPO 正式分数。涉及 T4 的均分与差值按交付报告公布的两位小数计算。[T4 交付结果](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/16#issuecomment-7433763241)

| 指标 | T1 | T4 | T4 + DAPO step 100 | 较 T1（百分点） | 较 T4（百分点） | >10 个百分点目标（较 T1） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 数学（MathVerse、ReMI） | 48.98% | 58.11% | 59.67% | **+10.69** | **+1.56** | 达成 |
| 综合（MMMU-Pro、MMBench） | 68.34% | 74.37% | 74.27% | **+5.93** | −0.10 | 未达成 |
| 七项等权均值 | 59.73% | 65.88% | 66.44% | +6.71 | +0.56 | — |

DAPO 相对原 T4 的数学收益主要来自 ReMI（+3.15 个百分点），综合基本持平，其中 MMMU-Pro 提升 0.23 个百分点，MMBench 下降 0.43 个百分点。

### 七项正式评测结果

| 基准 | T1 | T4 | T4 + DAPO step 100 | 较 T1（百分点） | 较 T4（百分点） | 每组题数 | 截断数（率），T1 / T4 / DAPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MathVerse | 52.39% | 61.17% | 61.14% | +8.76 | −0.03 | 3,940 | 35 (0.888%) / 0 / 6 (0.152%) |
| ReMI strict exact | 45.58% | 55.04% | 58.19% | +12.62 | +3.15 | 2,600 | 8 (0.308%) / 5 (0.192%) / 18 (0.692%) |
| MMMU-Pro | 49.65% | 60.17% | 60.40% | +10.75 | +0.23 | 1,730 | 10 (0.578%) / 1 (0.058%) / 12 (0.694%) |
| MMBench | 87.03% | 88.57% | 88.14% | +1.12 | −0.43 | 4,329 | 0 / 1 (0.023%) / 0 |
| GQA | 59.88% | 59.99% | 59.96% | +0.08 | −0.03 | 12,578 | 0 / 30 (0.239%) / 96 (0.763%) |
| ScienceQA | 95.49% | 96.38% | 96.93% | +1.44 | +0.55 | 2,017 | 0 / 1 (0.050%) / 5 (0.248%) |
| MindCube | 28.12% | 39.86% | 40.32% | +12.20 | +0.46 | 21,154 | 1 (0.005%) / 1 (0.005%) / 59 (0.279%) |

T1 和 DAPO 全部 48 个分片、48,348 条生成及计分记录均通过校验。T4 交付报告也记录了 48/48 分片及相同的七项完整分母。三组总体截断分别为 T1 54/48,348（0.11%）、T4 39/48,348（0.08%）、DAPO 196/48,348（0.41%）。MMBench 采用完整 CircularEval 旋转组评分，表中的题数为生成记录数。

### 评测复现与运行状态

使用 T1 同款 `project15-think-seed43-v1` 协议、Think / seed 43 / 单次生成、temperature 1.0，并继承 checkpoint 的 top-k 20、top-p 0.8。推理后端为 vLLM 0.18.0，lmms-eval 固定在 `88b23e2` 及 T1 审核过的补丁，判分模型为 Qwen3-VL-32B-Instruct。沿用原 T1 评测的 `eval-runs/project15-think-seed43-20261203/assets` 固定数据资产，包括 MMBench、MathVerse 快照和 ReMI 的已固定标注回放。[正式协议](project15_think_seed43.md)

T4 交付报告采用相同的采样、后端、判分配置和完整分母，运行标识为 `mopd_router_3ep_quality_final_project15_think43_49736af`，权重来自 Open-MOPD `mopd_router_3ep_quality_20261112_153849/final_hf`（step 351）。其评测 identity SHA-256 为 `74930d5a34894f55949609583075b6267e06ea3fb40fb53612293e53931633d5`。已核对 `49736af` 与 T1 评测版本 `17d92aa` 的协议 YAML、Python 评测实现、任务配置、补丁及 ReMI exact 评分器完全一致。T4 的逐题归档和数据资产指纹、历史 step 351 导出与本次收到的 T4 初始化权重的内容等价性仍待独立复核。[T4 交付结果](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/16#issuecomment-7433763241)

本次运行标识为 `t4_dapo_rolling_step100_think_seed43_midterm7`，评测权重为共享运行目录中的 `eval-early-step100/checkpoint`（step 100，独立 Val 等权均值 78.28125%）。运行清单身份 SHA-256 为 `ed471c73027937880aa7b7964c0e15a37bf6117a457c6c5891c1fcd948615a39`。

启动命令为 `bash scripts/eval/run_pinned_eval.sh --protocol project15-think-seed43 --think-mode think --stage b6`。ReMI 使用 `python scripts/sft_rl/remi_reeval.py --mode exact --jsonl "$REMI_REPLAY" --label-jsonl "$REMI_LABELS" --aggregate-mean`，其中回放文件为本次运行目录下的 `b6/remi/full/replay/remi.jsonl`，标注文件来自固定数据资产下的 `remi_replay/raw_responses/qwen3vl8b_ReMI_test_len65536_maxtok1024_raw.jsonl`。独立复查确认 ReMI 使用完整 2,600 题分母，七项得分及截断数与正式 validator 回执一致。

- 训练任务在公共科研项目 3 号机房-2 使用 8×H200，于 12 月 22 日 17:09 UTC 成功结束并释放节点。Step 300 的完整续跑状态已核验 8 个 rank 的 25 个归档。[QZ 训练任务](https://qz.sii.edu.cn/jobs/distributedTrainingDetail/job-6384fa6b-98cd-4d35-8ff3-44124632e3cc?spaceId=ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6)
- Step 100 的提前评测在公共科研项目 3 号机房使用 8×H200，于同日 04:24 UTC 成功结束并释放节点，smoke 56/56 题验收通过。[QZ B6 任务](https://qz.sii.edu.cn/jobs/distributedTrainingDetail/job-ba86ca45-f436-49f9-99b3-43bf0e590e32?spaceId=ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6)

共享运行目录 `run-public-20261220-rolling` 在项目盘保留 `dapo/full/checkpoints/global_step_100` 的最佳 HF 权重和 `global_step_300` 的续跑状态与 HF 导出。最终权重选择及对照分数见同目录下的 `eval/completed.json`。训练使用 `74cd598`，评测使用 T1 固定版本 `17d92aa`。
