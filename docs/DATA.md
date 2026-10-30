# 数据来源与准备

本项目使用 TRIP 的 Cloze 任务：训练集 799 对故事、开发集 322 对故事、测试集 351 对故事。当前实验使用训练集和开发集；下载完整官方文件不意味着运行了测试集评测。

原始带物理状态标注的数据来自官方仓库 [sled-group/Verifiable-Coherent-NLU](https://github.com/sled-group/Verifiable-Coherent-NLU)，具体文件是 [all_data/www_2s_new.json](https://github.com/sled-group/Verifiable-Coherent-NLU/blob/main/all_data/www_2s_new.json)。官方另有 [Hugging Face 数据集](https://huggingface.co/datasets/sled-umich/TRIP)，但本项目的数据读取器使用上述原始 JSON 中的逐句状态标注，不以旧的 HF Cloze 导出文件替代它。

在项目根目录运行：

```bash
python scripts/download_data.py
python scripts/download_data.py --help
```

下载器只使用 Python 标准库，把约 39.3 MB 的文件放到 `data/orig/www_2s_new.json`，并核对本实验记录的 SHA256：

```text
de38580617e0d9ecd7d2414bb979b781ee299c96f1281138c9614f23cddb297b
```

已有文件哈希相同时直接复用；已有不同内容时保留原文件并报错。下载不完整或哈希不符时不会安装该文件。`--output` 可以指定另一个保存位置；核心数据读取器仍默认使用上面的项目内路径。如果上游文件将来改变，请先核对版本，不要直接取消哈希验证。

派生的 RL parquet、SFT 训练样本和挑战集由仓库中的准备脚本生成。`data/challenge/contrast_templates.json` 是本项目新编情境题的模板；另外的改写题和干扰句题由官方开发集转换而来，应保留来源说明。生成的数据文件和原始第三方数据不作为代码许可证的一部分。

截至 2026-10-30，本地原始数据副本没有附带许可证文件；官方仓库页面没有列出 LICENSE，[官方 HF README](https://huggingface.co/datasets/sled-umich/TRIP/blob/main/README.md)的元数据为 `license: []`。因此本仓库不为 TRIP 数据声明 MIT、CC 或其他未经来源确认的许可证，下载和使用时保留官方归属与引用。

引用：Shane Storks, Qiaozi Gao, Yichi Zhang, and Joyce Y. Chai. 2021. *Tiered Reasoning for Intuitive Physics: Toward Verifiable Commonsense Language Understanding.* Findings of EMNLP 2021.
