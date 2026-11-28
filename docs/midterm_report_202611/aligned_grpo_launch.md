# T1/T5 对齐 GRPO：自有运行时一键启动

T1/T5 使用我们自己的 Dual-Track-OPD/veRL 训练链路、aligned v2 评分器和独立
Geometry3K 监控集。PR #18 只提供 T2/T3 的 RL 训练量、公共超参数和提示协议参照；
本流程**不需要**原 collector、原 hybrid runtime、原 OSS v3 或原验证集。

RL full 固定为 `400 global steps × 256 prompts × 8 rollouts`，即 102,400 次 prompt
consumption、819,200 条轨迹。smoke 保留同一批量和公共优化器配置，仅执行 1 个
global step。旧 `midterm_t1_base_grpo.yaml`、`midterm_t5_base_sft_grpo.yaml` 的
50-step/16-prompt 配置不能用于这次比较。

## 0. 直接复制的命令

从 `HW-SFT-RL-Eval` 仓库根目录执行。不需要手动 export、编辑 Python 路径、填写 JSON
或准备原实验归档。脚本已内置共享 Python、Dual-Track-OPD、数据、模型和输出路径。
不要只覆盖 `STORAGE_ROOT`/`RUN_ROOT` 来迁移运行位置；aligned YAML 中的绝对路径也必须同步
调整并重新核验。当前交付按已内置的共享路径执行，不需要设置这些变量。下面的命令已默认
使用第 1 节的初始 H200 执行配置，不需要另加资源参数。

```bash
# T1：完整 batch 的 1-step smoke。
bash scripts/hpc/run_midterm_aligned_grpo.sh T1 smoke --execute
# 实际完成第 3 节检查后，把 NAME 换成真实复核人。
bash scripts/hpc/run_midterm_aligned_grpo.sh T1 approve-smoke --reviewer NAME --confirm-semantic-smoke
# 仅在需要释放 smoke 权重空间时执行；此操作不可撤销，日志和审计回执保留。
bash scripts/hpc/run_midterm_aligned_grpo.sh T1 cleanup-smoke --execute
bash scripts/hpc/run_midterm_aligned_grpo.sh T1 full --execute
```

T1 full 验收并释放 GPU 后，再运行 T5。T5 必须先完成这次配置的 SFT，不能拿旧的
step 600/700 或目录名含 step 6939 的未验收文件代替最终 parent。

```bash
# T5：先完成独立的 SFT 阶段。
bash scripts/hpc/run_midterm_aligned_grpo.sh T5 sft-smoke --execute
bash scripts/hpc/run_midterm_aligned_grpo.sh T5 approve-sft-smoke --reviewer NAME --confirm-semantic-smoke
bash scripts/hpc/run_midterm_aligned_grpo.sh T5 sft-full --execute

# SFT full 完成后，再执行 GRPO smoke/full。
bash scripts/hpc/run_midterm_aligned_grpo.sh T5 smoke --execute
bash scripts/hpc/run_midterm_aligned_grpo.sh T5 approve-smoke --reviewer NAME --confirm-semantic-smoke
# 可选：仅在 SFT full 已完成且 SFT/GRPO 两个 smoke 都已审批后清理。
bash scripts/hpc/run_midterm_aligned_grpo.sh T5 cleanup-smoke --execute
bash scripts/hpc/run_midterm_aligned_grpo.sh T5 full --execute
```

smoke/full 去掉 `--execute` 会准备/复用固定数据、做真实 CPU dataset inspect 并打印训练
命令，但不启动训练。GRPO 入口还会执行或哈希校验复用全量 prompt 过滤：T1/T5 分别至少
保留 25,600/14,848 行，使 `ceil(400/epoch_upper_bound) × 256` 个样本足以到达 400 步。
过滤回执位于 `setup/t1-rl-filter.json`、`setup/t5-rl-filter.json`，不会把过滤后行数冒充为
原始 30k/15k 数据量。过滤缓存校验数据、模型/tokenizer、prompt/图片参数、过滤代码、
依赖版本和最低保留行数；纯执行资源变化不会重跑全量过滤。contract 中保留创建时配置哈希，
复用输出另列当前活动配置哈希，原回执与 contract 均不被改写。上述任一过滤语义变化仍会
拒绝复用。每次只运行一个 8-GPU 阶段；脚本用文件锁拒绝并行启动。

`cleanup-smoke` 是不同的显式删除动作：不带 `--execute` 会拒绝执行，带 `--execute` 表示确认
永久删除 smoke 权重。只有当前任务所有阶段的 smoke 都已人工审批才能清理；它会先复核配置、
日志、launch/completion receipt 和 final/best 模型，再删除数值 checkpoint，保留日志及其他
审计文件。T5 因包含 SFT/GRPO 两阶段，在 SFT full 之前不能执行此清理。清理不是训练或恢复，
不需要网络或 GPU。

## 1. 实际执行的配置

- 启动器：`scripts/hpc/run_midterm_aligned_grpo.sh`。
- 训练入口：`Dual-Track-OPD/scripts/sft_rl/run_midterm.py`，底层为
  `scripts/sft_rl/run_grpo_mmf.sh` / `run_sft_warmup.sh`。
- Python：`/inspire/hdd/global_user/mengweicheng-240108120092/lzy/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python`。
- veRL：`/inspire/hdd/global_user/mengweicheng-240108120092/lzy/fc-opd-storage/backends/verl-qwen35-v090-cu132`。
- 实验配置：`midterm_t1_base_grpo_aligned_v2.yaml` 和
  `midterm_t5_base_sft_grpo_aligned_v2.yaml`。
- 奖励：`midterm_aligned_rule_reward.py`，覆盖两份训练数据实际出现的全部 11 种类型。
- Base：固定 Qwen3-VL-8B-Instruct revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。

优化器、采样、长度、clip、图片像素和保存/验证频率均显式传给真实 Hydra 配置。
`norm_adv_by_std_in_grpo=True` 使用 UID 内 8 个样本的样本标准差（`G-1`，epsilon
`1e-6`）。KL reward/loss 均关闭，不配置 teacher 或 OPSD 生效字段。

8×H200 141GB 的初始执行配置为 actor/rollout log-prob nominal token budget **32768**、
rollout `max_num_batched_tokens=65536`、vLLM `gpu_memory_utilization=0.80`。这些是减少
micro-batch 切分和增加 rollout KV 空间的执行参数，**不增加**全局 batch 256、mini-batch
256、rollout.n 8 或 400 步。ref 字段同步为 32768，但无 KL 时不会启用 reference worker。
T5 SFT 的 global batch 64 和 token budget 98,304 不变。

这里的 token budget 决定动态切分次数；后端按注意力负载均衡后，单个 micro-batch 的实际
token 数可能超过 nominal budget，不能把它当作严格显存上限。vLLM 的
`free_cache_engine=True` 保留，训练前释放 rollout 权重和 KV cache。32768/0.80 是待验证的
H200 起点，不是已测得的安全峰值；不要未经 smoke 直接将 actor budget 提到 65536。

我们的标准 veRL 会在 `total_training_steps=400` 停止，但外层循环仍受
`total_epochs` 限制。T1/T5 分别使用 4/7 作为足够的循环上限，**不是**把数据只跑
4/7 轮，也不宣称这与参考 resolved YAML 的 `total_epochs=3` 逐字段相同。最终实际步数、
唯一 prompt 数和 optimizer update 数必须从日志核对。

T5 SFT 保持 148,054 行、global batch 64、3 epochs、每 epoch 2,313 步，总计 6,939
updates、444,096 example consumptions，每 epoch drop 22 行。T5 GRPO smoke 绑定本次
SFT smoke 的 step-1 parent；full 只接受本次 SFT full 的 step-6939 parent。

## 2. 数据、评分和独立监控集

T1 使用固定顺序的 MOPD 15k + RSTG 15k（30,000 行），T5 使用 RSTG 15k（15,000 行）。
不做 offline shuffle 或 dedup；dataloader shuffle seed 为 1。固定的 `unified.jinja`
只渲染一次原始题面为 user content，模型自己的 chat template 之后只应用一次；不加入
发布版 `<think>` system prompt，也不重复拼接选择题 options。

验证集从 Geometry3K 官方 test 601 条开始，先排除与两份 RL train 和 T5 SFT train 的
ID、规范化问题、问题答案对或图片字节重合，再以 seed 1 确定性选择 256 条并保持源顺序。
它是我们自己的几何数学监控集，不是 PR 原验证集，不覆盖全部奖励类型，也没有声称做了
语义或改写去重。完整输入、排除数量、文件 SHA 和所选 ID 写入 Git 外的
`assets/own-aligned-v2/validation_receipt.json`。

全量正确/错误答案回放在首次启动前执行。通过记录位于
`setup/aligned-reward-replay-v2.json`；已有记录必须明确为 `PASS` 才会复用。不可判分或
异常元数据在我们的评分器中得零分并保留诊断信息，不得称为 PR 的 binary-group mask。

所有数据、模型、日志、receipt、checkpoint 都在两个 Git 仓库之外。脚本会拒绝把这些
运行时输出放进 HWEval 或 Dual-Track-OPD 仓库。

## 3. smoke 人工验收

`approve-smoke` 只记录人工结论，不会自动证明训练语义。先检查真实日志和保存结果：

1. 256 个 UID，每组 8 条，共 2,048 条 rollout；记录 prompt 过滤前后行数。
2. v2 reward 正确消费 `reward_type` 和 `rule_solution_json`；抽查每种奖励，不可判分返回零。
3. 配置/日志没有 teacher、OPSD 或其他额外训练路由。
4. 至少一个有非零 advantage 的真实 actor optimizer update；loss、梯度和学习率合理。
5. step-1 final/best checkpoint 完整，并在独立 smoke 副本中实际恢复成功。
6. `completion_receipt.json` 表示进程和 checkpoint 已验证，日志无 OOM、NaN、reward 或保存错误。
7. 确认实际是 8×H200，并记录每个 rank 日志的 `perf/max_memory_allocated_gb`、
   `perf/max_memory_reserved_gb`、rollout/update 耗时；训练期间另开终端用下面的命令观察
   利用率与显存。显存占用高本身不等于吞吐提升，需同时检查生成和 actor 更新时间。

```bash
nvidia-smi --query-gpu=index,name,memory.total,utilization.gpu,memory.used --format=csv
```

若 OOM 或峰值接近 141GB，不要批准 smoke，也不要增大全局 batch；保留日志后先降低执行
profile 再重新 smoke。若 32768 有充足余量，也应先比较多步吞吐，再考虑逐步增加，而不是
直接把 actor budget 翻倍。单步 smoke 不能完全覆盖 full 的长尾 batch，full 初期仍需监控。

SFT smoke 同理检查 loss mask、监督 token、非空完成段、学习率/更新和 checkpoint 恢复。
复核命令会验证完成回执、当前配置、launch receipt、日志哈希及最终模型；缺文件、配置
改变或日志被改动都会拒绝。已有 review 不会被覆盖。

## 4. full、存储和结果解释

full 只有在对应阶段的 reviewed smoke 通过后才可执行。若已显式清理 smoke 权重，full
会改为同时核验 `smoke_weight_cleanup.json`：任务/阶段、final/best 路径、删除步骤、配置、
completion receipt 和日志哈希必须一致，且数值 checkpoint 与 protected 副本确实不存在；
缺失、篡改或残留权重都会拒绝启动。普通 `validate_stage_completion` 仍要求原始模型，不能
用清理回执替代 T5 SFT parent 或其他 full checkpoint。

训练完成后 orchestrator 验证 final/best 模型并写完成回执；zero exit 本身不算语义通过。
保存策略是 rolling keep 2，外加受保护的 best 和 final，成功后删除其他中间点；这不继承参考的
`save_limit=-1`。配置要求 full 启动前至少 384 GiB 可用，但该门槛不是容量保证，仍需监控真实
checkpoint 大小和剩余空间。

full 不是从 smoke 隐式 resume。每个 arm 从声明的 Base/SFT parent 开始，输出目录必须为空。
T2 的 Base revision 若不能证明与上述固定 revision 相同，T1/T2 仍有初始化不可比限制。
自有评分器、独立验证集、checkpoint 策略和标准 veRL loss/reduction 与 PR hybrid 实现的差异
必须保留在报告中。训练量对齐不自动证明方法优势；最终 B6 结果仍需按统一评测协议完成。
