# 实验结果与收尾报告

完整解读放在[仓库首页](../README.md)。本目录保存 2026-10-31 的结果快照，具体更新时间和文件哈希见 [snapshot.json](snapshot.json)。

本次快照包括原计划的 15 个训练结果、修复后追加的 3 个奖励模型、19 次 D 评测（13,680 条输出），以及 A/D 的助手逐条审阅。旧 RL 结果与修复后单次运行分别统计；SFT 本身不使用发生问题的权重传输机制。

| 目录 | 内容 |
|---|---|
| [closeout/a/](closeout/a/) | 120 条助手审阅、具体案例，以及修复后三条运行的训练过程分析 |
| [closeout/b/](closeout/b/) | 18 个模型、11,592 条开发集输出的重新评分，配置与哈希核对，新旧结果分表 |
| [closeout/c/](closeout/c/) | 三次 SFT、三次继续 RL、三个导出模型独立评测的证据和图表 |
| [closeout/d/](closeout/d/) | 360 对故事的审阅、19 个模型的结果核对、歧义样本敏感性分析 |
| [pilot/](pilot/) | 25 条历史运行、225 个检查点、144,900 条输出的自动分析 |
| [formal/](formal/) | 原计划 15 个模型的完整开发集比较；追加的单次复跑单列 |
| [sft/](sft/) | 既有 SFT 与解释保留轨迹 |
| [challenge/](challenge/) | 原计划 16 个模型各 720 条预测及汇总 |
| [challenge_clean/](challenge_clean/) | 修复后三个奖励模型各 720 条预测及汇总 |
| [rechecks/](rechecks/) | C 的导出模型独立加载评测与对照 |

D 的 `predictions/` 可直接用于案例分析：用 `example_id` 连接 `data/challenge/challenge_v1.jsonl` 的故事；`swap` 是 A/B 展示顺序，`raw` 是模型原文。B 的 `closeout/b/final_predictions.jsonl` 则保留 18 个模型的最终开发集输出；故事文本可从原始 TRIP 数据按 ID 查找。

## 分数与审阅约定

- A/C/V 逐层累积，分别表示答案、答案与冲突、答案与冲突及状态。分母是全部输入。
- `formal/`、B 的 CSV 和原始 JSON summary 中的分数为 0–1；D 的汇总 CSV 使用百分数或百分点，以 `units` 为准。C 的 CSV 同时含 0–1 分数与以 `_pp` 结尾的百分点变化。
- 三次运行的 `sample_sd` 是运行间样本标准差；追加的单次运行没有这一标准差。数据抽样区间不代表训练随机性的区间。
- A 的 120 条和 D 的 360 对均有助手逐条审阅意见。它们不是同学完成的真人审核；原人工审阅表和冻结语料未改动。
- D 的全量结果保留全部原标签。排除歧义题的结果是额外敏感性分析，所有模型使用相同的排除列表。
- 当前比较使用开发集和额外诊断题；最终 Test 尚未使用。

数据、评分代码和预测哈希均记录在相应审计文件中。发布时仅去掉机器上的个人目录前缀，分数和实际预测保持不变。`snapshot.json` 同时记录来源文件哈希与发布文件哈希。

## 重新生成分析

仓库提供图表、原始最终预测、逐条审阅和分析脚本；GPU 权重、中间训练输出及完整运行环境不放入 Git。

- `audit_result_integrity.py --source-root /path/to/experiment`：在保留原实验输出、数据和协议的目录上重算开发集分数。
- `analyze_closeout_a.py`：分析修复后训练轨迹并整理 A 审阅，具体参数见 `--help`。
- `analyze_closeout_c.py`：核对已有 SFT、继续 RL 和独立导出评测，支持 `--runs` / `--out`。
- `closeout_challenge_review.py` 与 `analyze_challenge_closeout.py`：整理已有逐条语义判断，并验证 D 的预测、汇总和敏感性结果。

这些脚本读取已保存产物，不会启动新训练。重新生成历史分析还需要相应运行目录；直接读本快照不需要 GPU。
