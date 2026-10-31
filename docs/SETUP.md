# 运行环境

## 只做 D 的检查、读结果和画图

推荐 Python 3.12。挑战集的 `--dry_run`、评分和完整性检查使用标准库，不需要下载模型。画图和准备训练数据需要：

```bash
python -m pip install -r requirements.txt
```

原始数据单独下载：

```bash
python scripts/download_data.py
```

## 运行模型或训练

实际实验环境的主包版本列在 `environment-tested.txt`。它记录已经跑过实验的环境，**不是可直接交给 pip 的依赖锁文件**。当前 verl 0.9.0 声明的 Transformers 上限低于这套环境实际使用的 5.15.1；项目通过 `scripts/patches/sitecustomize.py` 处理 Qwen3.5 接口兼容，RL 入口会自动加载它。

团队成员如果可以访问同一份已配置的训练环境，优先使用或克隆这份环境。例如，将下面路径替换为实际可读的环境目录：

```bash
conda create -n cse595 --clone /path/to/shared/training-env
conda activate cse595
source scripts/env.sh
```

如果是在另一台机器上重新配置，需要准备 PyTorch、Transformers、vLLM、verl 和对应 CUDA 依赖，再对照 `environment-tested.txt` 检查版本。这个仓库的 CPU 流程已单独检查；全新 GPU 环境的安装过程尚未验证。

实测资源：单次 RL 使用 2 张 A40；SFT 和单模型评测使用 1 张 A40。SFT 的 PyTorch 显存峰值约 17.5 GiB，整次任务还需要为运行时留出空间。集群上先申请计算资源，再在分配的节点运行；具体分区和账户按你们的集群配置填写。

`scripts/env.sh` 使用当前激活环境中的 Python，支持提前设置 `PY` 覆盖解释器。模型默认使用 Hugging Face 的缓存位置，也可以设置 `HF_HOME`。首次运行默认允许下载模型；已经缓存齐全后，可用 `HF_HUB_OFFLINE=1` 离线运行。

并行 RL 需要每个实验使用独立的 `RAY_TMPDIR`，训练入口会自动设置。`sitecustomize.py` 根据这个目录给权重传输地址加入命名空间，避免独立 Ray 集群重复使用相同 job ID 时互相干扰。使用自己的启动脚本时，也应为每个并行任务分别设置该变量。

先运行 [B 指南](B_REWARDS.md)中的两步训练检查，或 [D 指南](D_CHALLENGE.md)中的 5 对样本评测，确认环境正常后再运行完整实验。

## 服务器目录与 GitHub

相对路径从各自当前目录解释，不能让另一台服务器自动看到你的文件。即使在同一集群，也要确认共享文件系统和读取权限。组员通过 GitHub 克隆代码，通过共享存储另取模型权重，两种文件不必放在同一个目录。
