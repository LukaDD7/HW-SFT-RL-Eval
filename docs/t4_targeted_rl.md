# T4 后续强化学习

[2026-12-22 训练与 B6 评测结果、数据配比及 Val 曲线](t4_targeted_rl_progress_20261222.md)

从 T4 交付的 Open-MOPD `mopd_router_3ep_quality_20261112_153849/final_hf`（MOPD step 351）初始化。T3 的同一起点继续跑了 400 步 RLSD/RLRT。接收 checkpoint 后核对导出来源。公开 route-v2 step351 与该导出的权重等价性仍待核验。 [T4 交付](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/16#issuecomment-7433763241) · [T3 交付](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/15#issuecomment-7410996842)

## 目标与基线

提升基线是 T1（Base → GRPO，RL step 400）。同一轮正式评测中，T1 的七个分项均高于 T5 和 T6。按中期评测定义，每类两项等权，目标是两类均分相对 T1 的绝对增幅均超过 10 个百分点。正式结果使用七项 Think、seed 43、每题一次、temperature 1.0 的入口。 [中期结果](https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/25f30b1/docs/midterm_report_202611/t3_baseline_think_seed43_comparison.md) · [正式评测入口](project15_think_seed43.md)

| 类别 | T1 分项得分 | T1 均分 | 本次目标均分 |
| --- | --- | ---: | ---: |
| 数学 | MathVerse 52.3858，ReMI 45.5769 | 48.98135 | >58.98135 |
| 综合 | MMMU-Pro 49.6532，MMBench 87.0275 | 68.34035 | >78.34035 |

表中阈值从报告展示的分项得分计算。用独立训练验证集选择 checkpoint，验收时按正式分母计分，以未舍入的分项得分计算对 T1 的两类分差，并报告截断率。

## 数据

T3 的后续 RL 使用固定发布版 `RL-RSTG-ZVP-train-15k`，9,000 道来自 Cauldron，6,000 道来自 MMFineReason。发布版数学领域共 4,600 道（几何 2,400、代数和图像 1,300、算术 800、统计 100），自然 VQA 和自然计数共 5,000 道。原始候选筛选、难度阈值和选题 seed 仍待核对。T3 训练 shuffle seed 为 1。 [T3 子集与策略审计](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/20#issuecomment-7311219824) · [固定数据版本](https://huggingface.co/datasets/lzy-vlm-lab-opd/RL-RSTG-ZVP-train-15k/tree/df005b52aead28acf57b05a1f30487a220d398bb)

| 类别 | ViRL39K | 原 T3 RL | 训练合计 | 独立验证 |
| --- | ---: | ---: | ---: | ---: |
| 数学 | 6,400 | 1,600 | 8,000 | 320 |
| 综合 | 4,600 | 2,400 | 7,000 | 280 |

- 数学保留 T3 几何、代数、算术、统计题，新增 ViRL39K 几何 2,700、非几何 3,200、需计算差值、比例或统计量的图表 500 道。
- 综合从 ViRL39K 取科学 1,650、广义 STEM 500、社科 350、表格／图解／图表 1,450、空间推理 650 道，加上 T3 原有科学、抽象逻辑、空间关系及图表文档题。
- ViRL39K 先取公开 7B pass rate 在 0.125–0.875 的题，再取公开 32B pass rate 在 0.125–1.0 之间且小于 1.0 的题，同档用固定 seed 的哈希排序。两组公开分数用作难度先验。收到 T4 后以实际 rollout 的混合正确率核对每类难度。 [ViRL39K 固定版本](https://huggingface.co/datasets/TIGER-Lab/ViRL39K/tree/812ec617dea4bc8a4e751663b88e4ebb7de4d00e)
- 图像必须可读且数量与占位符一致。排除无法绑定判分规则的题和明显含解答的题面。针对四个目标评测集检查规范化长题干（至少 48 字符）、图片原字节、解码像素和 SHA-256，以及 64-bit pHash 汉明距离 ≤2。训练和验证共用一套去重索引，再按各子集配额独立哈希留出 4%。这些检查覆盖识别到的重合，改写题、裁剪图和 T4 上游训练重合仍需额外证据。

实产数据共 32 个 Parquet 分片，占用约 1.1 GiB，清单 SHA-256 为 `6a466a743b2643aa4adfe60e702c738e09991276de78f8b62d10a9af9ecb90ea`。逐行回读核验图片占位符、分区去重及正确和未闭合答案对照。veRL 使用本地 Qwen3-VL-8B-Instruct Base processor 的 4,096 token 过滤保留了全部 15,000 道训练题和 600 道验证题。实际 T4 processor 复查也已通过，保留全部 15,000 道训练题和 600 道验证题。

## 方法

首轮用 veRL 0.9.0 同步训练中的 DAPO 组件。每题生成八条，二元可验证奖励以完整的 `<answer>` 为入口。选择、布尔、数学等价和短答案各用对应规则。GRPO 同组全对、全错时没有正确性的相对优势。同步采样按准确率方差过滤这些组并补齐更新批次。沿用 token-mean 与非对称 clip `[0.20, 0.28]`，输出上限 8,192 token。规则只给 0／1，超长软惩罚未启用。 [DAPO](https://arxiv.org/abs/2503.14476) · [VL-Rethinker 的多模态混合组证据](https://arxiv.org/abs/2504.08837)

- 300 更新步，每步 64 个有信号组 × 8 条有效 rollout，合计目标 19,200 组、153,600 条进入训练的 rollout。动态补采会增加实际生成量。学习率 `1e-6`、10 步 warmup、1 个 PPO epoch，每 50 步保存和验证。
- `--algorithm grpo` 使用同一数据与训练参数，运行已有的 veRL V0 路径。用于同数据对照或 V1 兼容性回退。T3 的混合自教师方案可作为历史参照。
- 数据、采样、更新步数与 T3 不同。本轮观测到的相对提升归于整套训练方案。训练配额描述候选题比例，动态补采后的比例取决于各类答对和答错混合组的分布。每类留出奖励和答题格式完整率用于跟踪训练。正式测试样本仅用于集合排查和最终评测。

## 运行

从这个 worktree 执行。训练数据和运行产物使用 Git 外的持久目录。`TRAIN_PYTHON` 指向现有 `va-opd-qwen35-v090-cu132-r595-v1/bin/python`，使用已验证 `483b8a0` 的 veRL checkout。`CUDA_HOME` 指向现有 `cuda132-toolchain`。`RUN_ROOT` 应位于有空间保存两份含优化器状态及 HF 导出的项目盘。两个阶段分别写到 `dapo/smoke` 和 `dapo/full`。

```bash
LAB_ROOT=$(cd ../.. && pwd)
TRAIN_PYTHON="$LAB_ROOT/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python"
T4_DATA="$LAB_ROOT/fc-opd-storage/outputs/t4-targeted-rl-20261218/data"
export CUDA_HOME="$LAB_ROOT/envs/cuda132-toolchain"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

需要重建数据时，为 `T4_DATA` 选一个新目录，再提供固定训练快照和正式评测资产。

```bash
VIRL39K_ROOT="$LAB_ROOT/dataset/ViRL39K"
T3_RL_SNAPSHOT="$LAB_ROOT/projects/Dual-Track-OPD/data/downloads/RL-RSTG-ZVP-train-15k"
EVAL_ASSETS="$LAB_ROOT/eval-runs/project15-think-seed43-20261203/assets"
"$TRAIN_PYTHON" -m dual_track_opd.training.t4_data \
  --virl-root "$VIRL39K_ROOT" --rstg-root "$T3_RL_SNAPSHOT" \
  --eval-assets "$EVAL_ASSETS" --output "$T4_DATA"
```

拿到 T4 导出后，设置 `T4_CKPT` 和 `RUN_ROOT`，然后检查输入和运行 smoke。

```bash
"$TRAIN_PYTHON" -m dual_track_opd.training.t4_launch \
  --checkpoint "$T4_CKPT" --data "$T4_DATA" --run-root "$RUN_ROOT" \
  --mode full --inspect

"$TRAIN_PYTHON" -m dual_track_opd.training.t4_launch \
  --checkpoint "$T4_CKPT" --data "$T4_DATA" --run-root "$RUN_ROOT" \
  --mode smoke --execute
```

已生成的 `T4_DATA` 可直接使用。CPU `--inspect` 读取完整训练和验证数据，检查传入 checkpoint 的实际 processor、图片与 prompt 长度。检查 GPU smoke 两步实际更新、混合组、答题格式、验证和 HF 导出后执行全量。省略 `--execute` 和 `--inspect` 会用实际 veRL Hydra schema 解析配置并打印命令。中断后使用同一条命令和运行目录可从 veRL 保存的状态继续，启动清单记录权重、数据、奖励及配置身份。

```bash
"$TRAIN_PYTHON" -m dual_track_opd.training.t4_launch \
  --checkpoint "$T4_CKPT" --data "$T4_DATA" --run-root "$RUN_ROOT" \
  --mode full --execute

EVAL_CKPT="$RUN_ROOT/dapo/full/checkpoints/global_step_300/actor/huggingface" \
EVAL_RUN_NAME=t4_targeted_rl_step300 \
  bash scripts/eval/run_pinned_eval.sh
```

`train.log` 记录有效步骤和训练指标，`resolved.yaml` 记录实际 veRL 配置，`completed.json` 记录最终导出。正式评测沿用现有入口的 smoke 和 full 顺序、checkpoint 默认采样参数以及固定的判分模型。ReMI 使用 strict exact 全 2,600 题。每项都记录完成数与截断率。 [评测环境与资源](project15_think_seed43.md)

启智 worker 按提交任务所属的项目挂载项目盘。提交前把 T4 导出放到 worker 能读取的存储，并核对配置和全部权重分片。训练日志和完成回执写在 `--run-root`。如果用户盘空间有限，为 smoke、全量和后续恢复提供同一个 `--checkpoint-root`，指向任务所属的项目盘。正式评测读取 `completed.json` 中的 `export.path`。
全量每 50 步保存并验证一次。保存与验证间隔在启动时读取。全量滚动续跑可以从已有检查点切换到同一频率的保存与验证周期。

## 项目盘滚动检查点

启智的 DAPO 续跑使用 `--checkpoint-root "$PROJECT_CHECKPOINT_ROOT" --rolling-checkpoints`。
该选项将项目盘作为 veRL 的工作保存目录，并在运行目录生成一份经过补丁检查的 veRL 副本。
各 rank 仍按原顺序收集 FSDP 状态，模型、优化器和 RNG 分片通过文件锁顺序写盘。

全量保存先写到同一项目盘的隐藏目录，校验所有 rank 的训练状态和 dataloader 后再发布
`global_step_<N>`，随后更新 `latest_checkpointed_iteration.txt` 并回收旧续训状态。
训练验证按数学与综合的 reward mean@1 等权平均选最优。最优模型从 FSDP 分片合并为 BF16 HF
checkpoint，导出路径记录在 `best_validation.json`。项目盘保留这一份最优模型和最近一次完整续训状态。
两者同一步时共用目录。训练结束后，将最终导出路径写入 `completed.json`，供 T1 同协议评测读取。

替换实例使用同一运行目录和检查点目录。启动器校验并恢复已发布的最近断点，必要时修复目录已发布
但 tracker 尚未更新的中断。Smoke 通过后可回收其测试权重，以固定步数的全训最终导出执行与 T1
step 400 相同的 Project15 Think seed 43 smoke 和七项全量评测。
