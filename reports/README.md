# 已有结果快照

2026-10-31 更新：这些 RL 结果来自通信隔离修复之前的运行，方法比较正在复核。请同时阅读 [运行问题与复核安排](runtime_integrity_note.txt)；下面的快照文件及其原始分数保持不变。

快照时间（UTC）：2026-10-30T23:09:44.372488+00:00。这是上传时已完成的结果，不是后台训练的实时状态。尚未完成的实验保持空值，不当作零分。

| 目录 | 内容 |
|---|---|
| `pilot/` | 15 组历史实验的训练曲线、错误分类、汇总和输出案例 |
| `formal/` | 正式方法比较：逐次运行以及已完成运行的均值/标准差 |
| `sft/` | SFT 结果及解释保留表，待运行的继续训练标为 pending |
| `challenge/` | D 的汇总表和说明 |
| `challenge/predictions/` | 9 个已完成模型各 720 条实际输出，可直接分析案例 |
| `challenge/summaries/` | 上述模型按题目类型、展示顺序和情境对的汇总 |

D 的预测通过 `example_id` 对应 `data/challenge/challenge_v1.jsonl` 中的故事；`swap` 表示是否交换 A/B 展示顺序，`raw` 是模型原文。同学可以用这些文件先做案例分析和画图，不需要模型权重。

模型列表：answer_s1, answer_s2, answer_s3, base, conflict_s1, conflict_s3, sft_s1, sft_s2, sft_s3。计划总共 16 次评测。

单次模型的 JSON summary、`formal/` 和 `sft/` 的分数使用 0–1。D 的 `challenge/aggregate_*.csv` 已换算成百分数或百分点，请按 `units` 列读取，画图时不要再乘 100。中文报告展示百分比。`method_comparison.csv` 的标准差是重复运行间的样本标准差，不是置信区间。正式实验均来自开发集或 D 的额外诊断题，尚未使用最终 Test。

`predictions/` 保留原始预测；`summaries/` 仅去掉了个人机器的绝对目录前缀，分数与数据哈希没有改变。模型名称中的 `answer_s2/s3` 对应历史复用的 `grpo_answer_kl_s2/s3`。新仓库的从头训练入口使用 `formal_answer_s2/s3`，因此这些快照应作为历史结果阅读，不直接覆盖新运行的结果目录。

所有文件的来源及哈希见 `snapshot.json`。新增实验请创建新的结果目录，并明确标注快照时间。
