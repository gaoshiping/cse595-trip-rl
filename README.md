# TRIP × RL — CSE595 小组项目

我们研究一个问题：**只奖励模型答对，模型给出的解释会发生什么变化？**

TRIP 每道题给出两段故事，其中一段不符合物理常识。模型需要选出合理的故事，再指出另一段故事内部互相矛盾的两句话，并解释相关物体的状态。例如，前面说剪刀已经坏了，后面却直接用它剪纸。

| 小组任务 | 具体问题 | 从这里开始 |
|---|---|---|
| A | 只奖励答案时，解释从哪一步开始变差？具体错在哪里？ | [训练过程与错误分析](docs/A_ANALYSIS.md) |
| B | 额外奖励冲突句和物理状态，各自改善了什么？ | [三种奖励比较](docs/B_REWARDS.md) |
| C | 先教会正确解释，再只奖励答案，解释还能保留吗？ | [监督学习与解释保留](docs/C_SFT.md) |
| D | 换个说法、多一句无关内容或换个后续情节，模型还会做吗？ | [故事变化评测](docs/D_CHALLENGE.md) |

## 第一次使用

仓库是私有的，需要先接受成员邀请，再克隆：

```bash
git clone git@github.com:gaoshiping/cse595-trip-rl.git
cd cse595-trip-rl
```

只读代码和已有结果不需要 GPU。D 的数据完整性检查甚至只需要 Python 标准库：

```bash
python scripts/eval_challenge.py --model Qwen/Qwen3.5-2B --name check --dry_run
```

正常输出应包含 `pairs: 360`、`prompts: 720` 和 `partial: false`。它不会运行模型。

需要做分析、画图或准备训练数据时，在自己的 Python 3.12 环境中安装 CPU 依赖：

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/validate_challenge.py
```

原始 TRIP 文件约 39 MB，下载器会检查文件哈希。GPU 训练环境见 [环境说明](docs/SETUP.md)；数据来源见 [数据说明](docs/DATA.md)。

## 先看已有结果

2026-10-31 更新：发现并修复了并行 RL 的通信地址冲突，正在做同种子复跑核对。现有 RL 方法比较暂作为待复核结果；SFT 训练不使用这一通信机制。见[运行问题与复核安排](reports/runtime_integrity_note.txt)。

- [结果快照说明](reports/README.md)：快照时间、已完成范围、文件位置。
- `reports/pilot/`：已有训练曲线、错误分类和真实输出案例。
- `reports/formal/method_comparison.csv`：不同方法的完整开发集结果。
- `reports/challenge/`：D 的比较表、逐条预测和各模型汇总。

这些是带日期的已完成结果快照。自己新跑的结果写入 `results/` 和 `outputs/`，不会混入快照。模型权重和训练环境不放进 Git。

## 怎么读分数

| 文件中的字段 | 含义 |
|---|---|
| `accuracy`（A） | 选对合理故事 |
| `consistency`（C） | 选对故事，而且找对不合理故事中的冲突句 |
| `verif_strict`（V） | 前两项正确，而且物体、属性和状态通过本项目评分器 |

三个比例都以全部评测输入为分母。V 不是“答对以后，解释再答对的概率”。完整开发集包含 322 对故事，每对交换一次 A/B 顺序，所以共有 644 个输入。

## 代码在哪里

```text
scripts/trip_data.py           读取原始 TRIP 标注
scripts/trip_common.py         提示词、输出解析、A/C/V 评分
scripts/verl_reward_trip.py    三种主要奖励
scripts/run_formal_rl.sh       B 的统一训练入口，也用于 C 的继续训练
scripts/run_sft_formal.sh      C 的监督学习和开发集评测
scripts/eval_challenge.py      D 的单模型评测
scripts/analyze_*.py           训练过程、解释保留和故事变化分析
data/challenge/                冻结的 D 数据及人工复核表
experiments/                   统一参数和实验命令清单
docs/                         四项任务的运行与分析说明
reports/                      已完成结果的快照
```

[实验说明](docs/EXPERIMENTS.md)解释统一设置、运行名称及评分细节。默认实验使用训练集和开发集，最终 Test 留到方法确定后评测。

## 小组协作

每位同学用自己的分支，例如 `git switch -c d/challenge-analysis`。新增结果请使用独立实验名称；准备共享的表格、图和案例放到 `reports/` 的新子目录，并写清数据版本和模型。

服务器上的相对路径只对同一文件系统、且有目录权限的人有效。GitHub 克隆适用于不同服务器；如果需要已有模型权重，再单独约定共享目录。
