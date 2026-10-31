# 最终实验与独立论文

论文源码位于 [`final_paper/`](../final_paper/main.tex)，与 proposal 分开。共享编辑使用[独立 Overleaf 论文项目](https://www.overleaf.com/project/6ae65207374fe1802dbdf3c5)。作者为 Annie Huang、Chengxuan Chen、Harry Jieliang Liuson、Shiping Gao，Group 2。老师要求正文最多 11 页，参考文献和附录不计入；不需要凑满 11 页。

## 为什么还要补跑

上一阶段已经完成原定实验，但早期并行 RL 的权重传输地址存在冲突。重新计算保存的回答可以核对分数，却不能证明当时的训练没受影响。因此最终主表只使用修复通信隔离后的运行。

| 比较 | 已有可复用训练 | 本轮新增训练 | 论文回答的问题 |
|---|---:|---:|---|
| 只奖励答案 | 1 | 2 | 答案提高时，解释是否也提高？ |
| 再奖励冲突 | 1 | 2 | 定位冲突的奖励改善了什么？ |
| 再奖励状态 | 1 | 2 | 完整解释奖励能否进一步改善状态解释？ |
| SFT 学习解释 | 3 | 0 | 解释监督提供怎样的起点？ |
| SFT 后继续答案奖励 | 0 | 3 | 已学会的解释能保留多少？ |

另加一个未进行本任务训练的初始模型，共 16 个模型。每个模型固定使用 RL 第 200 步或 SFT 第三轮，不挑表现最好的种子。最终 Test 不用于选参数或模型。

## 每个模型评测什么

1. 完整开发集：322 对故事，交换顺序，共 644 个输入。用于独立复核，并与训练曲线区分。
2. 最终 Test：351 对故事，共 702 个输入。等本轮全部训练完成后统一评测。
3. 故事变化集：360 对、720 个输入，分原题、局部改写、插入无关事件、新后续情节。继续使用原冻结版本和同一份敏感性排除列表。

A 是答案正确率；C 还要求冲突句对正确；V 还要求实体、属性和状态通过项目评分器。三个指标都以全部输入为分母。V 的语义限制、单条案例和敏感性分析保留在论文中。

## 查看进度与结果

[`reports/final/progress.md`](../reports/final/progress.md) 是最近一次 GitHub 同步的快照，不是实时网页。服务器实时报告可运行：

```bash
python scripts/report_final_progress.py --root /data3/shiping/595nlp_final
```

训练结束后仍需导出模型和独立评测，因此“200 步”不等于最终交付完成。主表只有三次重复都完成后才作为最终比较。旧 RL 结果仍在历史报告中，不混入最终均值。

生成的最终统计分别位于 `reports/final/analysis/`、`reports/final/c_retention/`、`reports/final/challenge_analysis/`。原始评测回答位于 `reports/final/evaluations/` 和 `reports/final/challenge_eval/`。缺失结果不是零分。

## 在自己的电脑重算表格

安装 `requirements.txt` 并运行 `python scripts/download_data.py` 后，下面命令只读已经同步的预测，不调用模型：

```bash
# 开发集进度表；最终结果全齐后改成 --splits dev test，并去掉 --allow-incomplete。
python scripts/analyze_final_results.py \
  --evaluations reports/final/evaluations --out results/final/analysis \
  --splits dev --allow-incomplete --skip-curves

# 三次 SFT 与对应后续 RL 的独立评测对照。
python scripts/analyze_clean_retention.py \
  --eval-dir reports/final/evaluations --out results/final/c_retention \
  --skip-plots

# D 的冻结数据与逐条评分核对；完整结果时可加 --require-complete。
python scripts/analyze_final_challenge.py \
  --input_dir reports/final/challenge_eval \
  --review_dir reports/closeout/d --out_dir results/final/challenge_analysis
```

训练曲线需要服务器上的中间验证输出；GitHub 上提供已经生成的图和曲线 CSV。`experiments/final_protocol.json` 和 `final_manifest.json` 保存原始运行设置、哈希与服务器命令，作为本轮证据记录。换服务器重训应使用已有的可移植入口 `scripts/run_formal_rl.sh`，按文档配置环境和 GPU；不要直接执行清单里的旧服务器绝对路径。

## 编辑论文

- 打开 `final_paper/main.tex`；正文按任务分在 `sections/` 中。
- A/B：`ab_results.tex`；C：`c_retention.tex`；D：`d_robustness.tex`。
- `generated/`、`tables/`、`figures/` 由统计脚本生成。修改正文即可，不要手改表格里的分数。
- 独立 Overleaf 项目已建立；主文件为 `main.tex`，使用 pdfLaTeX。下载目录中的 ZIP 是可单独编译的源码备份。
- 分工按小组要求保留 A–D，写在 `sections/work_division.tex`。最终提交前共同通读结果和结论。
- 后续同步会先拉回 Overleaf 上修改的正文，再生成最终结果表；自动上传仅更新 `generated/`、`tables/`、`figures/`。如果生成文件也被手工改过，同步会停止并保留双方内容。

此仓库中的 PDF 是论文草稿；同步到 GitHub 或 Overleaf 不代表已经提交 Canvas/OpenReview。逐条语义审阅由助手完成，尚未被写成同学签署的真人审核。
