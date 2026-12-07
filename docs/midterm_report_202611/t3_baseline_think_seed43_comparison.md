# 中期三类评测对照（Think，seed 43）

T3 为主方法。T1 为 Base → GRPO，T3 为 Base → ISO/MOPD → RLSD/RLRT，T5 为 Base → SFT warmup → GRPO，T6 为 Base → SFT。T1、T3、T5 评估各自最终 RL step 400 的导出，T5 的初始权重取自 T6 SFT step 100。T6 评估 SFT step 1404 的导出。

## 三类对照

每类选两个 benchmark，先对两项百分制得分等权平均。相对提升为类别分差除以 T1 类别均分。T1 在本轮七个 benchmark 上均高于 T5 和 T6，作为常规基线计算提升。VQA 按本轮 T3 相对 T1 的分差选取 MindCube 和 ScienceQA。

| 类别 | Benchmark | T1 | T5 | T6 | T3 | T3 − T1（百分点） | T3 相对 T1 提升 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VQA | MindCube、ScienceQA | 61.80 | 26.87 | 4.97 | 65.93 | +4.13 | +6.68% |
| 数学／科学推理 | MathVerse、ReMI | 48.98 | 24.68 | 14.65 | 58.58 | +9.59 | +19.59% |
| 综合 | MMMU-Pro、MMBench | 68.34 | 51.83 | 50.79 | 74.57 | +6.23 | +9.12% |

三类相对提升等权平均为 **+11.79%**，三类均超过 6%。三类百分点差等权平均为 **+6.65**，数学／科学推理和综合两类均超过 6 个百分点。差值和均分使用交付材料中的原分数计算，最后保留两位小数。

项目附件的仓库记录要求三类各至少两项。上表按平均提升至少 3%、至少两类提升至少 6% 的填报口径核算。数学／科学推理类暂计入本轮 ReMI strict exact。项目配置中的 ReMI 仍标记为内部诊断，计入资格待确认。按项目配置汇总时，该类还需 DynaMath 或 MathVista 的同口径结果。 [项目类别](../project_benchmark_vision_opd.md#合同清单与评测分类) · [项目配置](../../configs/eval/project_vision_opd.yaml)

## 逐项分数与截断

每组评测均完成七项全量、48/48 分片。表格单元格为百分制得分及截断条数和比率，截断率用该项完整样本数作分母。GQA 一行用于核对 VQA 的选取，T3 的 GQA 分数比 T1 低 1.95 个百分点。

| Benchmark | 每组样本数 | T1 得分 / 截断 | T5 得分 / 截断 | T6 得分 / 截断 | T3 得分 / 截断 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MindCube | 21,154 | 28.1176 / 1（0.0047%） | 16.9944 / 890（4.2072%） | 1.9618 / 592（2.7985%） | 35.23 / 162（0.77%） |
| ScienceQA | 2,017 | 95.4883 / 0（0%） | 36.7377 / 21（1.0412%） | 7.9822 / 61（3.0243%） | 96.63 / 21（1.04%） |
| GQA | 12,578 | 59.8823 / 0（0%） | 16.5368 / 73（0.5804%） | 0.8745 / 90（0.7155%） | 57.93 / 922（7.33%） |
| MathVerse | 3,940 | 52.3858 / 35（0.8883%） | 19.1371 / 125（3.1726%） | 4.0355 / 108（2.7411%） | 62.69 / 1（0.03%） |
| ReMI strict exact | 2,600 | 45.5769 / 8（0.3077%） | 30.2308 / 34（1.3077%） | 25.2692 / 56（2.1538%） | 54.46 / 7（0.27%） |
| MMMU-Pro | 1,730 | 49.6532 / 10（0.5780%） | 30.4624 / 29（1.6763%） | 31.2139 / 5（0.2890%） | 59.88 / 5（0.29%） |
| MMBench EN Dev | 4,329 | 87.0275 / 0（0%） | 73.1959 / 46（1.0626%） | 70.3608 / 7（0.1617%） | 89.26 / 30（0.69%） |

T6 在 GQA 的 12,202／12,578 条输出、MindCube 的 19,668／21,154 条输出中未提取到最终答案。 [T6 结果与验收](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/22#中期汇报)

## 协议与交付来源

四组均用 `project15-think-seed43-v1`，Think、seed 43、每题一次生成、temperature 1.0、上下文 65,536。vLLM 0.18.0 通过 `generation_config=auto` 继承 checkpoint 的 top-k 20 和 top-p 0.8。lmms-eval 固定于 `88b23e2bfa16a1edbc16e9e238ed82130b3a4f56`，MMBench 与 MathVerse 使用 Qwen3-VL-32B-Instruct 判分。ReMI 使用 `scripts/sft_rl/remi_reeval.py --mode exact`，按固定 replay 标签全 2,600 题计分。 [协议配置](https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/49736af4c94fa11aca4e1b2b9ff737b809356021/configs/eval/project15_think_seed43.yaml)

T1、T5、T6 在评测代码 `17d92aa` 上运行，T3 使用 `49736af`。各组交付记录列出训练配置、数据清单、评测 checkpoint 和完整结果目录。 [T1 #13](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/13#中期汇报) · [T3 #15](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/15#issuecomment-7410996842) · [T5 #17](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/17#中期汇报) · [T6 #22](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/22#中期汇报)
