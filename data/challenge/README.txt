TRIP challenge set v1

新同学请先读 docs/D_CHALLENGE.md：任务解释、直观例子、操作命令和待接手工作。

用途
检查模型在局部改写、无关事件和后续情节变化后，是否仍能选对故事并解释物体状态。
这是额外诊断集，不是 TRIP 最终 Test；未从 Test 选择样本。

构成
100 对原始开发集故事 + 100 对局部改写 + 100 对插入无关事件。
另有 30 组新编情境，每组两个版本，改变共同的后续情节使合理故事翻转，共 60 对。
总计 360 对；每对交换 A/B 展示顺序，完整评测为 720 个输入。
100 对开发集来源覆盖 54 个原始故事家族；置信区间按故事家族分组抽样。

来源与复核
开发集样本按变换规则适用性及固定随机种子选择，没有依据模型输出挑题。
改写保留实体、句子顺序和状态标注；无关句插入后同步平移冲突编号和状态索引。
新编题标记 source_split=authored_synthetic，保留启发它的开发集 ID，单独报告。
构造、程序检查和独立 AI 语义复核已完成；真人复核待完成。
human_review.tsv 中的拟定答案不是已经完成的真人判断，reviewer/decision 等字段待填写。
原题 221-C1 对“未通电的烘干机中放衣物”的冲突标注存在歧义，复核时记录讨论，
不要把继承的标注问题误写成改写引入的问题。

实验范围
paraphrase 是保守的局部词法/句法改写，不代表任意自由改写。
distractor 是明确发生在别处的无关事件，不是涉及同一物体的对抗干扰。
新编情境题覆盖九种物理属性；冲突位置固定为第 2、4 句。因此重点看答案、状态、
两个情境版本及两种展示顺序是否全部正确，不能只用冲突位置分数证明泛化。

文件
challenge_v1.jsonl：冻结的故事、标签、变换记录和来源。
manifest.json：数量、来源 ID、版本与 SHA256。
contrast_templates.json：生成 30 组新编情境所用的场景模板。
human_review.tsv：供小组填写的真人复核表；请保留已有填写内容。
experiments/challenge_frozen.json（仓库目录下）：评测使用的数据哈希记录。

CPU 检查（在仓库目录运行）
  python scripts/eval_challenge.py --model Qwen/Qwen3.5-2B --name d_check --dry_run
  python scripts/validate_challenge.py --out results/d_onboarding/validation.json
第二条需要原始 data/orig/www_2s_new.json；也可通过 --source 指定外部原始文件。
两条命令都不加载模型。标准答案得分 100% 是评分程序检查，不是模型实验结果。

复现构建时写入新目录，保留正式数据和已填写的复核表：
  python scripts/build_challenge.py --out results/d_rebuild
  python scripts/validate_challenge.py --data results/d_rebuild/challenge_v1.jsonl --out results/d_rebuild/validation.json
同样可以追加 --source /path/to/www_2s_new.json。重新构建不会覆盖已有复核表。

评测与输出
完整单模型命令见 docs/D_CHALLENGE.md。模型可为 Hub ID 或本地 Hugging Face 权重目录。
首次运行允许下载模型；HF_HUB_OFFLINE=1 时只使用已缓存文件。
默认 vLLM；--backend hf 使用 Transformers。统一贪心生成、关闭 thinking、最多 512 token。
--limit 是调试用故事对数量，结果会标注 partial；不能混入正式完整比较。
<name>_challenge.jsonl 保存原文、解析、金标准与逐条得分。
<name>_challenge.summary.json 保存分条件 A/C/V、两个顺序都正确、变换前后保留率、
两个情境版本都正确等指标。条件保留率同时给出原题正确数量这个分母。

中断后可用原命令重新运行：完整且设置一致的结果直接复用；不完整尝试保留在 _attempts/。
已有完整结果但设置不同，请换 --name；显式 --overwrite 也会先归档旧结果。
评测开始和结果写入前都会核对数据哈希。数据已用于模型比较后，修订应另建版本并重跑各模型。
