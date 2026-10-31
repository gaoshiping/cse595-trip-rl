# B：比较三种奖励

B 要弄清楚：模型得到哪一部分的奖励，哪一部分的解释能力就会改善吗？训练时要求模型始终输出同一种 JSON，只改变奖励计算。

| `--mode` | 奖励 | 要检验的效果 |
|---|---|---|
| `answer` | A + 0.1 × 格式正确 | 只奖励选项时，解释是否被忽略 |
| `answer_conflict` | A + 0.1 × 格式正确 + 0.5 × C | 奖励冲突句能否改善定位 |
| `tiered` | A + 0.1 × 格式正确 + 0.5 × C + 0.5 × V | 奖励状态是否进一步改善完整解释 |

A/C/V 的定义见仓库 README。格式奖励只检查字段和类型，不检查解释真假。三个模式都使用相同模型、提示词、训练数据和训练步数。

## 准备数据

在仓库目录、已配置好的训练环境中运行：

```bash
python scripts/download_data.py
python scripts/prep_rl_data.py
```

生成 `data/rl/train.parquet`（1,598 条）和 `data/rl/dev.parquet`（644 条）。每对故事使用两种展示顺序；标准答案仅传给奖励函数，不进入模型提示词。

## 运行比较

每次正式 RL 实验使用两张 GPU。独立服务器上先设置分配给自己的 GPU；如果集群调度器已经设置 `CUDA_VISIBLE_DEVICES`，沿用调度器的设置。

第一次使用训练环境时，先运行两步检查：

```bash
bash scripts/run_formal_rl.sh --exp check_answer --mode answer --seed 1 --smoke
```

确认正常后运行正式实验，三条命令依次执行，不会自行启动并行任务：

```bash
bash scripts/run_formal_rl.sh --exp formal_answer_s1 --mode answer --seed 1
bash scripts/run_formal_rl.sh --exp formal_conflict_s1 --mode answer_conflict --seed 1
bash scripts/run_formal_rl.sh --exp formal_tiered_s1 --mode tiered --seed 1
```

再将实验名和 `--seed` 同时改成 2、3，各重复一次，共九次。所有命令也列在 `experiments/formal_manifest.json` 中。

统一设置为：Qwen3.5-2B、200 步、学习率 1e-6、每个提示采样 8 个回答、KL 系数 0.001、输出最多 512 token。每 25 步评测完整开发集。`run_grpo.sh` 是底层入口，`run_formal_rl.sh` 会为正式比较设置相同的 KL 和显存相关参数。

## 看哪些输出

以 `formal_conflict_s1` 为例：

- `outputs/formal_conflict_s1/metrics.jsonl`：每步训练指标。
- `outputs/formal_conflict_s1/val/0.jsonl`、`25.jsonl` … `200.jsonl`：各阶段的逐条开发集输出。
- `outputs/formal_conflict_s1/formal_completed.json`：完整训练、644 条评测和权重导出都完成后才生成。
- `checkpoints/formal_conflict_s1/hf_step200/`：可供 D 直接评测的 Hugging Face 权重。

最新的修复后单次比较见 `reports/closeout/b/post_fix_comparison.csv`；旧三次重复保留在 `reports/formal/`，其中 RL 训练包含通信修复前阶段。两组结果应分别展示。分析自己新跑的模型可以使用 A 的脚本：

```bash
python scripts/analyze_degradation.py --runs 'formal_answer_*' 'formal_conflict_*' 'formal_tiered_*'
```

## 交付内容

1. 一张三种奖励的 A/C/V 比较表，报告三次运行的均值和标准差。
2. 一张训练过程图：答案正确率与完整解释正确率怎样变化。
3. 选出同一道题在三种方法下的输出，说明冲突定位和状态解释各自改善了什么。
4. 检查模型是否只是反复填写固定物体、属性或句子编号；不要仅用格式完整率代表解释质量。

历史快照中的答案奖励第 2、3 次运行沿用名称 `grpo_answer_kl_s2/s3`；新仓库从头运行统一叫 `formal_answer_s2/s3`。二者使用相同的正式比较设置，不能把它们当成额外两次重复。
