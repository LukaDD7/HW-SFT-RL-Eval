# 中期 T1 / T3 评测对照

汇总日期为 2026 年 12 月 1 日。`RL-only` 对应 T1（Base + GRPO），最后一行对应 T3（Base → ISO/MOPD → RLSD/RLRT）。两行均使用最终 step 400 checkpoint 的 `auto` avg@4 成绩，temperature 1.0，seed 42–45，得分统一为百分制。

## 中期填报表

| 模型 | | 综合-Cauldron | | | 数学/科学 Reasoning | | | | VQA-Cauldron | | | **AVG** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | MMMU-Pro | MMBench | **综合 AVG** | ReMI | Dyna | MathVerse | **数学 AVG** | ViewSpatial-Bench | GQA | Science-QA | **VQA-AVG** | |
| base model（Qwen3-VL-8B-Instruct） | | | | | | | | | | | | |
| base model（Qwen3-VL-8B-Instruct） +think | | | | | | | | | | | | |
| SFT | | | | | | | | | | | | |
| SFT-then-RL | | | | | | | | | | | | |
| RL-only | 50.81 | 83.31 | **67.06** | 28.29 | | 54.14 | **41.22** | | 61.30 | 93.96 | **77.63** | **61.97** |
| ISO+vero-opsd-rlsd+MOPD+优化教师配对 | | | | | | | | | | | | |
| ISO+vero-opsd-rlsd+MOPD+rlsd-rlrt | 58.01 | 85.50 | **71.75** | 46.48 | | 66.90 | **56.69** | | 61.40 | 85.13 | **73.26** | **67.24** |

每组等权平均双方已有的 benchmark。数学 AVG 用 ReMI 和 MathVerse，VQA AVG 用 GQA 和 Science-QA。最右 AVG 等权平均三个组均分。空白格表示本表暂无对应成绩。均分和差值都按源分数计算，最终显示两位小数。

## T3 相对 T1 的变化

- **百分点差** = T3 组均分 − T1 组均分。
- **相对提升** = (T3 组均分 − T1 组均分) ÷ T1 组均分 × 100%。

| 分组 | T1 → T3 组均分 | 百分点差 | 相对提升 |
|---|---:|---:|---:|
| 综合 | 67.06 → 71.75 | +4.69 | +7.00% |
| 数学/科学推理 | 41.22 → 56.69 | +15.47 | +37.54% |
| VQA | 77.63 → 73.26 | −4.37 | −5.63% |
| 三类等权汇总 | 61.97 → 67.24 | +5.27 | +8.50% |

## 结果来源与复核

- T1 取提交 `d7eb446` 的 [B6 报告](t1_grpo_b6_results.md)和[逐 seed 成绩](t1_grpo_per_seed_results.csv)。
- T3 取 2026 年 11 月 30 日评测包中 `b6_score_matrix.json` 的 T3 汇总，评测运行名为 `t3_mopd_rstg15k_rebuilt_20261128_v7_auto_midterm7_avg4`。
- 两轮均记录 lmms-eval 0.7.1 (`88b23e2`) 及 MMBench、MathVerse 的 Qwen3-VL-32B-Instruct judge。ReMI 使用 strict exact，每轮分母为 2,600。MathVerse 的生成触顶率为 T1 的 35 / 15,760（0.22%）和 T3 的 3,810 / 15,760（24.18%），该项仍待结合原始输出复核。
