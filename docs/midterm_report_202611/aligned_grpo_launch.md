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
# 首次 full；旧输出目录必须不存在或为空。
bash scripts/hpc/run_midterm_aligned_grpo.sh T1 full --execute
# 仅在旧进程已停止且有完整 checkpoint 时续训。
bash scripts/hpc/run_midterm_aligned_grpo.sh T1 full --execute --resume
# 仅在旧进程已停止且完全没有 checkpoint 时，从 Base 重新训练。
bash scripts/hpc/run_midterm_aligned_grpo.sh T1 restart --execute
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

带 `--execute` 的 smoke/full 在数据准备和检查后启动脱离终端的 Python supervisor，然后返回，
**返回不代表训练完成**。不需要也不应该再添加 `nohup`、`&` 或 `disown`。supervisor 使用独立
session、脱离 stdin，并继承单实例文件锁；返回的 JSON 给出 supervisor PID、`driver.log`、
`pid.json` 和 `status.json` 路径。`status.json` 在进程退出时写入并记录 return code；运行中不存在
该文件不是故障。直接调用底层 `run_midterm.py` 不提供这层后台保护，服务器统一使用本 bash 入口。
数据准备/filter 阶段仍在终端中执行，真正训练启动后才脱离终端。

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
复核命令会验证完成回执、当前配置、launch receipt、日志哈希及最终模型；缺文件或日志被改动
都会拒绝。已有 review 不会被覆盖。唯一兼容例外是 **full GRPO** 的 `grpo.save_freq` 和
`checkpointing.rolling_keep`：例如旧 smoke 的 50/rolling-2 审批可在当前 25/rolling-1 下复用。
原 review/completion/launch/log 字节与哈希仍须完全一致，历史 resolved config 除这两个字段外
必须逐字段相同；学习率、数据、模型、资源或 smoke 配置变化仍会拒绝。

## 4. full、存储和结果解释

full 只有在对应阶段的 reviewed smoke 通过后才可执行。若已显式清理 smoke 权重，full
会改为同时核验 `smoke_weight_cleanup.json`：任务/阶段、final/best 路径、删除步骤、配置、
completion receipt 和日志哈希必须一致，且数值 checkpoint 与 protected 副本确实不存在；
缺失、篡改或残留权重都会拒绝启动。普通 `validate_stage_completion` 仍要求原始模型，不能
用清理回执替代 T5 SFT parent 或其他 full checkpoint。

训练完成后 orchestrator 验证 final/best 模型并写完成回执；zero exit 本身不算语义通过。
T1/T5 的 **full GRPO 每 25 步保存、每 50 步验证**，保存点为 25/50/.../400，验证点仍为
50/100/.../400，训练前不验证。smoke 仍是 1/1，T5 SFT 仍是 100/100。backend 独立处理两个
频率，同步 step 先保存再验证；不增加 validation 次数，也不改 400 步、batch 或优化器。

保存策略是 rolling keep 1，外加受保护的 validation-best 和 final。backend 在新 regular 完整保存后
才删除上一个 regular；成功后删除其他中间点。best 与 final 若来自同一步，仍可能有独立物理副本，
不宣称去重。这不继承参考的 `save_limit=-1`。配置要求 full 启动前至少 384 GiB 可用，但该门槛不是
容量保证。每 25 步保存会增加共享盘写入和潜在单步耗时；需监控真实 checkpoint 大小、tracker、
保存耗时和剩余空间，不能把 384-GiB preflight 或返回的 PID 当成容量/完成保证。

full 不是从 smoke 隐式 resume。每个 arm 从声明的 Base/SFT parent 开始。普通 `full --execute`
仍要求输出目录为空；已占用目录只有以下两种显式恢复路径，且文件锁会拒绝与旧任务并发：

- `full --execute --resume`：仅限 aligned full GRPO。tracker 必须指向 1–399 步的完整 checkpoint，
  8 个 model shards、8 个 optimizer shards、8 个 `extra_state` RNG/学习率调度器分片、`data.pt`
  和 HF 导出均存在且非空，配置/父模型一致；每个历史 attempt 也必须绑定声明的 Base/SFT parent。
  veRL 据此恢复 model、optimizer、RNG、学习率调度器和 dataloader；只有 HF 权重不够。第 N 次 attempt 使用
  `grpo_full.attempt_00N.log` 与 `grpo_full/attempts/attempt_00N/` 的 receipt/protector 文件，
  best-protector 同时读取上一段验证历史。真实 optimizer restore 仍需 GPU 验证。
- `restart --execute`：仅在没有 tracker 且没有任何数值 checkpoint 时允许，从 Base/SFT parent
  重新训练。不会删除、移动或覆盖旧日志/receipt，也不会伪造中断步数；之前未保存的 optimizer
  进度会丢失。如果存在 checkpoint，该命令拒绝并要求使用 `--resume`。

成功完成时 completion receipt 记录所有 attempt 的 launch/log 哈希，保留旧的 final-attempt 字段。
以上恢复操作都不能替代 smoke 审批，也不能用于 T5 SFT。若只是 Ray 心跳或 training step 暂停，
先确认 GPU 进程与平台状态；不要在旧任务仍可能运行时 restart。

T2 的 Base revision 若不能证明与上述固定 revision 相同，T1/T2 仍有初始化不可比限制。
自有评分器、独立验证集、checkpoint 策略和标准 veRL loss/reduction 与 PR hybrid 实现的差异
必须保留在报告中。训练量对齐不自动证明方法优势；最终 B6 结果仍需按统一评测协议完成。

## 5. 后台监控与验收

启动命令返回的 JSON 中，`status=running` 只表示 supervisor 尚存活；若启动后立刻退出则返回
非零 return code。训练是否推进必须看真实 step 和 checkpoint，不能只看 Ray 心跳。可用下面的
只读命令定位最近一次由本入口启动的 T1 supervisor（旧的前台任务没有这些文件）：

```bash
RUN=/inspire/hdd/global_user/mengweicheng-240108120092/lzy/fc-opd-storage/outputs/midterm-matched-grpo-20261125/own-runs/T1
JOB="$(ls -dt "$RUN"/background/* | head -n 1)"
cat "$JOB/pid.json"
tail -F "$JOB/driver.log"
# 退出后查看 return code；运行中该文件尚未生成。
cat "$JOB/status.json"
# 新策略第一个恢复点是 step 25；文件出现前不要宣称 checkpoint 已完成。
ls -d "$RUN"/grpo_full/global_step_*
cat "$RUN/grpo_full/latest_checkpointed_iteration.txt"
df -h "$RUN"
```

GPU 实例验收依次检查：终端退出后 supervisor/训练仍存活、step 1 有真实 optimizer 指标、step 25
完整保存并更新 tracker、step 50 完整保存后只清理旧 regular 且 protected best 仍存在，且此时才出现
第一次 full validation、旧 attempt 文件未改变。若测试恢复，
另需日志明确 `Resuming from .../global_step_N` 且从 N+1 推进。仅凭本地测试、进程启动、loss 有限或
生成 checkpoint 目录，不能判定 400-step 训练或 optimizer resume 已成功。

## 6. 训练完成后的当前七项 B6 Eval

当前验收不再使用本节旧 follow-up 的 auto/avg@4 配置。同步最新 HWEval `main`，
按 [共享验收合同](retraining/task_acceptance.md) 配置 immutable checkpoint、独立 run name、
环境、judge、数据资产和 Git 外输出目录，先运行 `EVAL_SMOKE=1 bash
scripts/eval/run_pinned_eval.sh`，检查真实 smoke 后去掉 `EVAL_SMOKE` 运行同一命令。
不传协议、模式或阶段参数，即与 T1 一样选择七项 Think、seed 43、temperature 1.0、
单次生成、`generation_config=auto` 和 checkpoint 默认 top-k/top-p。

T1 当前结果见 [Think seed-43 七项报告](t1_grpo_think_seed43_results.md)。T2/T3 也必须用
这个默认口径重跑，已有 auto/avg@4 分数只能作为历史记录，不能代替当前验收。

### 历史 avg@4 自动化记录（不用于当前验收）

以下保留旧 runbook 供复现历史运行，不得将其 avg@4 输出当作当前 Think seed-43 结果。
旧命令会显式选择 `b6-mixed`，不受最新 main 的新默认协议影响。

在 GPU 实例的 HWEval 仓库根目录只需执行下面一条命令。路径、离线设置、评测环境和
GPU/端口分配都已写入脚本，不需要手动 export，也不要再添加 `nohup`、`&` 或 `disown`：

```bash
bash scripts/hpc/run_midterm_grpo_eval_followup.sh T1 --execute
```

**默认只评 final step 400，不会自动把 final 和 best 各跑一遍 full。** 如果报告确实还需要单独的
validation-best 结果，另行执行 `bash scripts/hpc/run_midterm_grpo_eval_followup.sh T1 --role best --execute`；
两者使用不同的 run name 和输出目录。去掉 `--execute` 只打印绑定关系、资源和执行计划，不启动后台任务。
T5 的同名命令只有在其 aligned GRPO full 已通过本仓库的后台 supervisor 启动后才可使用。

follow-up 启动时只选择并绑定一次当前训练 supervisor，把其 `pid.json` 路径和 SHA 写入不可覆盖的
job 配置。后台 worker 等待这个确定的 `status.json`，不会改选后来新建的训练目录。训练非零退出会
直接终止，不调用 Eval；零退出后还会用训练环境调用 Dual 的
`validate_stage_completion(experiment, "grpo", "full")`，核验当前配置、所有 attempt 的日志/launch
receipt、400 步 final 和 T5 SFT parent。随后同时检查 final 与 protected-best 的 HF config、
tokenizer/preprocessor 和所有索引权重的存在性，再按 `--role` 选择其中一个。

两个阶段都只调用 canonical：

```bash
bash scripts/eval/run_pinned_eval.sh --protocol b6-mixed
```

先执行七项 smoke：GQA、MMMU-Pro、ReMI、ScienceQA、MindCube、MMBench、MathVerse，四次独立
生成的 seeds 为 42–45、temperature 1.0，聚合为 avg@4。smoke 非零退出、缺任何结果、样本/seed/
生成预算不对或 ReMI 不是每轮 8 行，都会阻止 full。full 会清除 `EVAL_SMOKE/SFT_RL_SMOKE` 和
`EVAL_LIMIT/SFT_RL_LIMIT` 等限制；六项 lmms 结果要求无 limit、每轮样本数一致且大于 8，ReMI
必须是 exact full-denominator 且每轮 **2,600** 行。七个 summary metric 均存在且有限才算技术验收通过。
不会混入 DynaMath、ViewSpatial 或旧六项协议。

正式 B6 默认使用 `think`。8 卡节点在 v2 用 8 张卡生成，在 v1 用 7 张生成卡和 1 张
Qwen3-VL-32B-Instruct judge 卡，两组任务并发。GPU 由 `CUDA_VISIBLE_DEVICES` 或
`EVAL_GPU_IDS` 指定，完整节点也可自动识别。历史 `auto` 续跑时传入 `--think-mode auto` 和
空的 `EVAL_GPU_IDS=`，使用原有 GPU、端口与输出。实机对比命令见[评测协议](../pinned_eval_protocols_20260916.md#single-node-gpu-profiles)。

输出统一位于 Git 外：

```text
/inspire/hdd/global_user/mengweicheng-240108120092/lzy/eval_runs/midterm-matched-grpo-20261125/
├── followup_jobs/<job_id>/{pid.json,progress.json,driver.log,status.json}
├── followup_jobs/<job_id>/{training_validation.json,smoke.log,smoke_validation.json}
├── followup_jobs/<job_id>/{full.log,full_validation.json}
├── midterm_t1_grpo_full_final_b6_avg4_think_smoke* # smoke 原始输出
└── midterm_t1_grpo_full_final_b6_avg4_think*       # full 原始输出
```

启动返回 JSON 中的 `status=running` 只表示 follow-up supervisor 已启动，**不代表 Eval 完成**。
查看 `progress.json` 可区分等待训练、训练校验、smoke、full 和完成；`status.json` 只在退出时生成，
`returncode=0` 且 `full_validation.json.status=PASS` 才是自动链路的技术终点。已有 job/output 不会
被覆盖或静默混入另一次运行；失败时保留现场，先检查对应日志和回执，不要反复复制启动命令。

自动验收不替代正式报告审核。full 结束后仍需按报告模板检查各任务原始样本完整性、错误样本、
judge 有效性和 truncation；若截断率较高，结果必须标为 format-limited，不能只凭七个有限分数宣称
方法优势。

ScienceQA、MindCube、MMBench、MathVerse 分别使用 `scienceqa_img_offline`、`mindcube_full_offline`、
`mmbench_en_dev_offline`、`mathverse_testmini_offline`，通过 `eval_tasks/opd_v1_offline` 读取本地
Parquet，避免离线实例访问 Hub。实测分母依次为 **2,017、21,154、4,329、3,940**；MMBench 是带答案的
dev，不是无答案的 6,666 行 test，MathVerse 保持既有 3,940 行 testmini。

MMBench 适配层只把小写 `l2-category` 映射为原评分器字段并解码 Base64 图片；MathVerse 只解码
Parquet 内嵌图片字节。两者随后都调用 pinned lmms-eval 原函数，prompt、judge 输入、评分和聚合不变；
B6 的四轮采样与各任务 token 预算也不变。canonical preflight 会在加载模型前检查
`assets/datasets/{ScienceQA-IMG/data,MindCube_lmmseval/full,MMBench/data,MathVerse}` 下对应的本地文件。

若一次 smoke 已留下部分输出后失败，保留现场并使用
`bash scripts/hpc/run_midterm_grpo_eval_followup.sh T1 --execute --resume-smoke`。该显式分支先核验
已有 manifest 的 run name、checkpoint、七项分组、四轮和采样协议，再调用 canonical 自带的 resume；
不删除已完成结果。full 输出仍禁止续跑或混入，首次运行及不加该参数时的 no-overwrite 行为不变。

### 空闲 GPU 并行 judged 组

使用历史 GPU 调度时，若 follow-up 已进入 full 并仍在运行 no-judge 任务，可在同一个实例另开终端执行：

```bash
bash scripts/hpc/run_midterm_b6_judged_sidecar.sh T1 --execute
```

该命令只并行运行 **MMBench + MathVerse**，不包含 VQA-v2，也不会停止或重启正在运行的 MindCube。
默认使用学生模型 GPU3:8003、judge GPU4:8004，与主线的 GPU0/1/2 和端口 8000/8001/8002 隔离；
模型、judge、数据集和离线环境沿用绑定的 follow-up，不需要手动 export。去掉 `--execute` 仅查看计划。

sidecar 启动时要求唯一匹配的 `RUNNING_FULL` follow-up、已通过的 training/smoke 审计以及不存在的 full
judged 输出目录，并绑定同一 checkpoint、run name、seeds 42–45、temperature 1.0 和完整分母。
它使用独立后台 job/server 日志；完成后先审计 MMBench/MathVerse 的四轮命令、返回码、样本数和 summary，
再写入不可覆盖的 `sidecar_handoff.json`。原主线进入 judged 阶段时通过 `.b6_sidecars/` 的文件锁等待，
只接管已审计的完整结果并跳过重复生成；sidecar 失败或结果不完整会保持失败，不会并行写同一 manifest。
sidecar 自身返回码为 0 只代表 judged 分组和交接完成，七项 B6 仍以原 follow-up 的最终 full 审计及后续
truncation/样本审核为准。


### 五项 Project15 独立扩展（不占原 B6 名次或总分）

使用全部 8 张 GPU 的 B6 完成后，在同一节点运行以下命令，扩展评测会复用其 checkpoint 并使用节点分配的 GPU。
默认 `think`，先通过五项 smoke，再开始 full：

```bash
bash scripts/hpc/run_midterm_b15_extension.sh T1 --execute
```

去掉 `--execute` 只打印计划。完整 8 卡分配使用 7 张生成卡和 1 张 judge 卡，复用已通过 full 审计的
B6 follow-up。可通过 `--followup-job-dir PATH` 指定已完成的 final/best 运行。
使用 `EVAL_GPU_IDS=` 时，通过三张空余卡与历史 B6 并行：

- worker `mmsi_blink`：学生 GPU5:8005，不启动 judge，顺序执行 MMSI-Bench、BLINK。
- worker `math_judged`：学生 GPU6:8006，本地 Qwen3-VL-32B judge GPU7:8007；先执行 MV-MATH
  replay 和 strict scoring，再执行 MathVista、MMVet。
- 两个 worker 在同一个 detached supervisor 内并行启动，各自独立跑四轮 smoke、结果审计和 full；
  某项 smoke 失败不会进入该 worker 的 full，也不会被另一项的成功掩盖。

新增集合**只有 MMSI-Bench、BLINK、MathVista、MMVet、MV-MATH**，不含 VQA-v2，也不加入
DynaMath/ViewSpatial。MMSI-Bench、MathVista、MMVet 分别使用已有的本地 Parquet 离线任务。
BLINK 使用新 `blink_offline` 组，保持 pinned lmms-eval 的 14 个子任务及原 prompt/process/scorer，
通过 `weight_by_size: false` 显式做子任务等权平均；它不是旧 flattened `blink_offline.yaml` 的
1,901 条样本加权准确率。默认四轮均为 seeds 42–45、temperature 1.0、Think，max-new-tokens
分别为 MMSI-Bench/BLINK/MMVet 2048、MathVista/MV-MATH 4096。

MV-MATH 仍是 **internal diagnostic**，不计入 community benchmark 宏平均。技术验收逐轮核对
replay 行数（smoke 8，full 2,009）、strict JSON 的 protocol/judge/rows、有限 strict 分数、四轮
values 与算术平均，并保留 `completion_gated_rows` 和 `judge_unparsed_or_unextracted`。因此不能只
交付一个均值而省略完成门控和 judge 有效性。

所有新输出均在 Git 外，且不改原 B6 manifest：

```text
/inspire/hdd/global_user/mengweicheng-240108120092/lzy/eval_runs/midterm-matched-grpo-20261125/
├── b15_extension_jobs/<job_id>/{job.json,pid.json,progress.json,driver.log,status.json}
├── b15_extension_jobs/<job_id>/workers/<name>/{smoke,full}.log
├── b15_extension_jobs/<job_id>/workers/<name>/{smoke,full}_{process,validation}.json
└── b15_extension/<worker_run_name>[_smoke]_{nojudge,judged}/...
```

Server 日志位于各 worker 的 `server_logs/`。已有 job/output 会拒绝覆盖，失败时先保留并检查对应现场，
不要删除输出后反复启动。若原 job 已终止、两个 smoke 子进程均为 0 且 full 从未开始，可运行：

```bash
EVAL_GPU_IDS= bash scripts/hpc/run_midterm_b15_extension.sh T1 --think-mode auto --resume-smoke --execute
```

该入口自动选择绑定当前 B6 source 的唯一原始失败 job；有歧义时用 `--resume-job-dir PATH` 显式指定。
它核对 checkpoint、run names、worker 资源配置和原 process/log 哈希，在启动前及 worker 内重新审计真实
smoke，然后创建新 job 和 `reused=true` 的 smoke validation，仅执行 full，不重新运行 smoke。旧 status/log
保持不变。任何 full 输出或原 full 执行证据存在都会拒绝恢复；full 仍禁止覆盖或续跑。去掉 `--execute`
可做不启动进程的检查。命令返回 `status=running` 只说明后台 supervisor 已启动，不是 Eval 完成。
技术终点要求 `status.json.returncode=0` 且每个 worker 的 `full_validation.json` 均为 PASS。正式报告仍须另做
原始样本完整性、错误样本、judge 有效性和 truncation 审查，并在表中把“原 B6 七项”和“这五项独立扩展”分开呈现。
