# C：先学习正确解释，再检验能否保留

这条实验线先用 TRIP 的人工标注训练模型输出正确解释，再继续做答案奖励 RL，比较解释能力在后续训练中的变化。SFT 使用标准回答做监督学习；后续 RL 仍采用与答案奖励基线相同的设置。

下面的命令均从仓库根目录执行。模型是 `Qwen/Qwen3.5-2B`，训练需要一张支持 BF16 的 CUDA GPU；答案奖励 RL 使用两张 GPU。先按照仓库 README 配置 Python 环境并准备 TRIP 原始数据。

## 1. 准备 858 条监督学习样本

原始数据放在 `data/orig/www_2s_new.json`。运行：

```bash
source scripts/env.sh
"$PY" scripts/prep_sft_data.py
"$PY" scripts/test_sft_pipeline.py
"$PY" scripts/test_sft_retry.py
```

脚本只读取训练与开发 split。它要求冲突的前后两个状态分别有明确标注，不把缺失值补成标准答案。一个故事如果有多个合法解释，按固定顺序选一个，保证每次生成相同的训练集。

当前数据版本中，799 对训练故事有 429 对满足条件。每对交换 A/B 顺序生成两条样本，因此得到 **858 条训练样本**。171 对开发故事满足同样条件，生成 342 条样本用于计算开发 loss。

输出文件：

| 文件 | 内容 |
|---|---|
| `data/sft/train.jsonl` | 858 条训练样本、标准回答和 token labels |
| `data/sft/dev.jsonl` | 342 条用于监测 loss 的开发样本 |
| `data/sft/manifest.json` | 覆盖率、属性分布、筛选规则和文件校验值 |
| `data/sft/*_excluded.jsonl` | 被排除的故事及原因 |

标准回答包含合理故事、冲突句编号、对象、属性和两个状态。构造后会调用项目评分器，确认每条标准回答的 A、C、V 均为 1。

模型看到的故事、指令和聊天模板不计入监督 loss：对应 label 为 `-100`。只训练它生成标准回答，包括回答结束标记；补齐批次长度的 padding 也不计入 loss。

## 2. 训练并自动完成开发集评测

推荐入口为 `run_sft_formal.sh`。下面示例使用 GPU 0；请按实际空闲 GPU 修改编号。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_sft_formal.sh formal_sft_s1 \
  --seed 1 --epochs 3 --lr 2e-5
```

其余两次运行使用相同设置，只更换实验名称和 seed：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_sft_formal.sh formal_sft_s2 \
  --seed 2 --epochs 3 --lr 2e-5

CUDA_VISIBLE_DEVICES=0 bash scripts/run_sft_formal.sh formal_sft_s3 \
  --seed 3 --epochs 3 --lr 2e-5
```

默认设置是微批量 1、梯度累积 16、3 轮训练，共 162 次参数更新。训练所有语言参数，冻结视觉参数，并保留完整模型结构。正式对照使用固定的最后一轮 checkpoint。脚本提供的 `best-dev-nll` 选项可用于单独的开发实验，不与固定最后一轮的正式结果混用。

训练完成后，包装脚本自动在 **全部 322 对开发故事、两种顺序，共 644 个输入**上生成回答。采用贪心解码，最多生成 512 token。这个完整评测与前面只有 342 条样本的开发 loss 检查是两个不同步骤。

首次运行允许 Hugging Face 下载模型。模型已经缓存、希望完全离线运行时，在命令前设置 `HF_HUB_OFFLINE=1`。脚本尊重该环境变量，不指定任何个人缓存目录。

## 3. 保存文件和失败重试

以 `formal_sft_s1` 为例：

| 路径 | 用途 |
|---|---|
| `outputs/formal_sft_s1/run_manifest.json` | 训练设置、数据校验值和软件版本 |
| `outputs/formal_sft_s1/metrics.jsonl` | 每步训练 loss、每轮开发 loss、显存与时间 |
| `checkpoints/formal_sft_s1/hf_model/` | 可供 vLLM 和 verl 使用的完整 HF checkpoint |
| `outputs/formal_sft_s1/completed.json` | 训练完成标记及成本统计 |
| `results/formal/sft/formal_sft_s1_full_dev.jsonl` | 644 条开发集预测 |
| `results/formal/sft/formal_sft_s1_full_dev.summary.json` | 完整评测指标 |
| `outputs/formal_sft_s1/evaluated.json` | 训练和完整评测均成功的标记 |

失败后，用同一条命令重试即可：

- 训练已完成且模型文件有效：复用模型，只补跑缺失的评测。
- 训练中断：把旧日志和部分模型移到 `outputs/failures/`、`checkpoints/failures/`，再按原设置从头训练。
- 训练与评测都完整：直接返回，不重复计算。
- 同名实验的参数不同：报错，要求使用新的实验名。

这里的恢复是“复用完整步骤或重新执行失败步骤”，没有从中断时的优化器状态继续训练。原来的 `run_sft_experiment.sh` 保留为兼容入口，实际转发到 `run_sft_formal.sh`。两个 shell 入口都可以通过完整脚本路径从其他目录调用。

## 4. 接续答案奖励 RL

先检查 SFT 的完整生成评测，确认它已经有可测量的解释能力。接着，把 SFT 模型作为答案奖励 RL 的起点：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_formal_rl.sh \
  --exp formal_sft_answer_s1 --seed 1 --mode answer \
  --model "$PWD/checkpoints/formal_sft_s1/hf_model"
```

另外两组分别使用 `formal_sft_s2` 和 `formal_sft_s3`，并保持对应的 seed。后续 RL 的数据、提示、奖励、KL、训练步数和评测方式与直接答案奖励基线相同。

已有结果后，可更新比较表：

```bash
"$PY" scripts/analyze_sft_retention.py
```

输出位于 `results/formal/sft_setup/`：`retention_summary.csv`、`retention_curves.csv` 和 `retention_summary.json`。未完成的实验标记为 pending，不会被写成零分。已完成结果的收尾审计见 [`reports/closeout/c/report_zh.txt`](../reports/closeout/c/report_zh.txt)，分别列出独立 SFT、继续训练过程和导出模型独立评测。

## 5. 看哪些指标

- **A：**合理故事是否选对。
- **C：**故事选择和冲突句是否都正确。
- **V：**故事、冲突句和物理状态是否都通过检查。

三个分数均以全部 644 个开发输入为分母。还要查看解析失败、生成截断和两种展示顺序均答对的比例。开发 loss 用来检查学习过程；最终方法比较使用生成回答后的 A/C/V。

保留实验优先比较后续 RL 自身的 **step 0 与 step 200**：它们采用同一个评测入口，便于判断解释表现是否下降。再结合训练过程曲线，检查下降出现在哪个阶段。

SFT 额外使用了标准解释监督，应同时报告训练样本覆盖、时间和 token 数。三个 seed 分别列出结果，再报告平均值与差异。Test 集留到所有设置确定后的最终评价。

## 6. 主要脚本对应关系

| 脚本 | 职责 |
|---|---|
| `prep_sft_data.py` | 筛选完整标注、生成标准回答和 loss mask |
| `run_sft.py` | SFT 训练、开发 loss、HF 模型导出 |
| `run_sft_formal.sh` | 训练、完整开发评测及重试入口 |
| `prepare_sft_retry.py` | 检查已有产物，决定训练、补评测或直接结束 |
| `analyze_sft_retention.py` | 汇总 SFT 与后续 RL 的解释表现 |
