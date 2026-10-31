D 收尾材料

先看 results_report_zh.txt 和 ipc_fixed_challenge_v.png。
19份完整评测逐条重新解析、评分并核对哈希：历史16份 + IPC修复后新3份seed1检查。
历史与新检查分开统计；没有宣称完成IPC修复后的三种子实验。

语义审阅
assistant_review.tsv：360对故事的具体AI审阅意见，含故事原文、变换证据和标记。
source_review_notes.txt：100个开发集来源逐条写出的AI语义审阅原稿，供脚本整合为完整审阅表。
review_summary.json：审阅范围、旧AI审查来源、冻结语料/原真人表哈希和敏感性掩码。
review_report_zh.txt：语义疑点的中文说明。
100对来源中37对建议复核：32对合理性/指代歧义、3对状态标注疑点、2对部分冲突对疑点。
每个来源连同原题/改写/干扰一起标记，共111对。这里的标记不表示确认官方标签错误。
原challenge_v1.jsonl及human_review.tsv未修改。真人审核仍待小组完成。

结果与图
comparison.json：19模型、四种子集的完整机器可读结果和输入审计。
input_audit.csv：预测来源、状态与SHA256；complete表示文件/评分校验完成，不等于训练过程无问题。
run_comparison.csv：每个运行、题型、子集的A/C/V及双顺序正确率。
method_comparison.csv：分开汇总历史重复与新seed1；单次结果没有重复间标准差。
context_comparison.csv：情境双版本、双版本且双顺序正确率。
retention_comparison.csv：变换前后配对差异、保留率与分母。
sensitivity_comparison.csv：剔除标记后相对全量结果的变化。
ipc_fixed_challenge_v.png/.pdf：新三模型全量结果与排除合理性歧义后的V对照。

子集定义
all：完整360对/720输入，作为主要结果。
exclude_label_ambiguity：排除32个歧义来源的三版本，共保留264对/528输入。
exclude_all_review_flags：排除37个标记来源的三版本，共保留249对/498输入。
flagged_only：单列111对/222输入的标记题，不含新编情境。
各CSV分数为百分比，差异为百分点；comparison.json内部比率仍为0–1。
同一敏感性掩码应用于所有模型，不改金标准，不根据模型表现挑题。

在原实验仓库目录复现（只用CPU和已有预测，不运行模型）：
  python scripts/closeout_challenge_review.py
  python scripts/analyze_challenge_closeout.py
  python scripts/test_challenge_closeout.py
完整来源检查需 data/orig/www_2s_new.json；生成图需 matplotlib。
GitHub中的快照直接阅读即可；上述脚本默认读取本地results/formal中的原始实验产物。
