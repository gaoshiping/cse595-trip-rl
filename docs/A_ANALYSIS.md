# A：分析解释在训练中怎样变化

2026-10-31 的收尾报告与助手逐条审阅记录放在 [`reports/closeout/a/`](../reports/closeout/a/)。修复后的三条运行单独分析；历史轨迹仍保留在下述 `pilot/` 中。原 120 条审阅样本由助手逐条阅读，不能称为同学完成的人工标注。

先看仓库 `reports/pilot/` 中的现有结果快照：`learning_curves.csv` 是训练过程表，`final_summary.csv` 是第 200 步结果，`main_pilot_dynamics.png` 和 `final_error_breakdown.png` 是过程图和错误分布图。

Git 仓库没有上传 A 所需的完整历史训练各检查点输出、模型权重或运行环境；已有图表是结果快照。重新分析需要本地保存的开发集预测，或者先运行自己的实验产生这些预测。D 的逐题预测另放在 `reports/challenge/predictions/`，不是这里所需的训练过程记录。

## 分析自己的输出

在项目根目录运行，先准备 CPU 分析环境和原始数据（见 [数据说明](DATA.md)）。分析用到 `numpy`、`PyYAML`、`matplotlib`，不需要 GPU。

```bash
python scripts/download_data.py
python scripts/analyze_degradation.py --runs formal_answer_s1 --out results/my_analysis
```

多个运行可以逐个列出，也可以用带引号的通配符：

```bash
python scripts/analyze_degradation.py --runs formal_answer_s1 formal_conflict_s1
python scripts/analyze_degradation.py --runs 'formal_*' --out results/formal_analysis
```

每个运行的输入位置是 `outputs/<运行名>/val/<步数>.jsonl`，例如 `outputs/formal_answer_s1/val/50.jsonl`。这些文件由本项目 RL 训练器保存；每行需要 `input`、`output`、`gts`、`accuracy`、`consistency`、`verif_strict`、`format_ok`。请保持原始字段，不要把 `run_eval.py` 的另一种输出结构直接改名放入这里。

每个验证文件必须包含完整开发集的 644 个输入，即 322 个故事对各测试两种 A/B 顺序。脚本按故事文本识别样本，再核对保存的答案标签与评分；不是靠文件行号对齐。正在写入或不足 644 行的文件会跳过，具体原因记录在 `provenance.json`。可以只分析一个运行、一个完整验证点；不要求同时具备全部历史实验，也不要求训练已经到第 200 步。

不传 `--runs` 时，只分析本地实际存在的历史 pilot 目录，并提示缺失的历史运行；一个都没有时给出准备输入的说明。`--extra-runs 'formal_*'` 可把正式运行追加到可用历史运行。缺少两条历史基线的 Hydra 配置时，只跳过对应的配置复用核对，不影响自己的结果评分。

## 结果怎样读

- `learning_curves.csv`：每个完整验证点的 A/C/V/F、错误分解和重复率。
- `final_summary.csv`：仅收录第 200 步的结果及故事对 bootstrap 区间；没有第 200 步时只有表头。
- `all_pilot_learning_curves.png/pdf`：所有所选运行的过程图，文件名沿用历史命名。
- `main_pilot_dynamics.png/pdf`：最多三个运行的简洁过程图；有历史主对照时优先展示。
- `final_error_breakdown.png/pdf`：仅在存在第 200 步输出时生成。
- `before_after_examples.txt`：从所选运行中筛选解释由正确变错误、答案仍正确的前后案例；没有符合条件的案例时会明确说明。
- `results_report_zh.txt`、`provenance.json`、`completion.json`：中文解读、输入与评分器哈希、全部分析完成标记。

A 是答案正确，C 是答案与冲突句都正确，V 是答案、冲突句和物理状态都正确，F 是字段结构完整。状态必须匹配实体、属性和取值。分母始终见该行 `n_inputs`；全量、明确矛盾状态子集和回退标注子集分别报告。独立状态匹配率与联合 V 是不同指标。原有评分器的句子编号转换规则保持不变，格式问题另列。

属性重复率仅统计属性名；完整状态模板重复率统计整个状态对象；完整解释重复率还包含冲突句编号。例如大量输出都写 `hygiene` 不意味着整条解释逐字相同。

## 人工复核

第一次分析会按每个运行已有的首、中、末验证点及自动错误类别抽样，生成 `human_audit_blinded.tsv` 与 `human_audit_private_key.json`。样本数量随输入变化；完整的 15 条历史 pilot 对应原来的 120 条。私有映射用于对应方法和阶段，由协调成员保管。

后续默认保留这两个文件及已有人工标注，不会重新抽样覆盖它们。需要新样本时加 `--regenerate-audit`，新表和映射保存在 `audit_versions/<UTC 时间戳>/`。已有表或映射缺失、不匹配时，程序保留原文件并提示修复。
