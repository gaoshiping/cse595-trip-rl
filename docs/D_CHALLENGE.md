# D：故事变化后，模型还能解释对吗？

D 要回答：**模型是否理解故事中的物理状态，能否在故事变化后继续给出正确答案和解释？**

我们做三种变化：换个说法、插入一句无关的话，以及改变后续情节。前两种应保留答案；第三种要求模型根据新情节改变答案。模型还需要指出不合理故事内部互相矛盾的句子，并说明哪个物体的什么状态造成矛盾。

## 现有数据与一个例子

| 条件 | 故事对数量 | 要检查什么 |
|---|---:|---|
| 原始开发集故事 `original` | 100 | 比较基准 |
| 局部改写 `paraphrase` | 100 | 换个说法后是否仍答对 |
| 插入无关事件 `distractor` | 100 | 多一句无关内容后是否仍答对 |
| 新编情境题 `context_contrast` | 60 | 30 个场景各有两个结尾，答案应随结尾改变 |

共 **360 对故事**，每对再交换 A/B 展示顺序，完整评测为 **720 个输入**。前三行来自同一批 100 对开发集故事，涉及 54 个原始故事家族。最终 Test 尚未用于这批实验。新编题单独标记来源和报告，不冒充 TRIP 官方标注。

下面是现有 `context_01` 的简化版本。两段故事的区别始终不变：

| 故事 A | 故事 B |
|---|---|
| Ada 把碗里的水加热，水完全成为液体。 | Ada 把碗里的水冻成一整块冰。 |

之后没有改变水状态的行为。分别接上两个结尾：

| A/B 共用的后续情节 | 合理故事 | 另一段故事为什么不合理 |
|---|---|---|
| 她立即把液态水从碗里倒进瓶子。 | A | B 中已结冰，却又当作液体倒出。 |
| 她立即把碗里的全部内容作为一整块冰拿起来。 | B | A 中仍是液体，却能作为整块冰拿起。 |

两次必须都答对，才能说明模型会结合后文判断。只看“加热”或“结冰”这一个动作，不能固定选某段故事。完整原题各有五句，见 `data/challenge/challenge_v1.jsonl`。

## 第一步：无需 GPU 的检查

先按照仓库 README 准备 Python 环境，以下命令均在仓库目录运行。CPU 检查只需要 Python 标准库，不加载模型。

```bash
python scripts/eval_challenge.py \
  --model Qwen/Qwen3.5-2B \
  --name d_check \
  --dry_run
```

预期为 `pairs: 360`、`prompts: 720`、`partial: false`。该命令核对数据哈希，不下载模型。

下载原始 TRIP 数据、确保存在 `data/orig/www_2s_new.json` 后，检查来源、句子编号和评分逻辑：

```bash
python scripts/validate_challenge.py \
  --out results/d_onboarding/validation.json
```

若原始文件已在别的目录，可追加 `--source /path/to/www_2s_new.json`，不必复制。验证器只选取其中的开发集。预期 `checks` 为 `passed`；“标准答案得分 100%”只是评分代码检查，不是模型成绩。

可运行 D 的全部 CPU 测试：

```bash
python -m unittest discover -s scripts -p 'test_challenge_*.py'
```

## 先用已经跑好的结果

如果现在要做案例分析或画图，可以跳过模型评测，直接读取仓库里的快照：

```bash
cat reports/challenge/report_zh.txt
python -m json.tool reports/challenge/summaries/sft_s1_challenge.summary.json
```

`reports/challenge/predictions/` 包含原计划 16 个模型的逐题输出；修复后追加的 3 个模型在 `reports/challenge_clean/predictions/`。用 `example_id` 连接 `data/challenge/challenge_v1.jsonl` 中的故事，`swap=1` 表示展示时交换了两段故事，`raw` 是模型原文。旧比较表在 `reports/challenge/aggregate_*.csv`；这些 CSV 使用百分数或百分点，按 `units` 列读取。新比较、360 对故事的助手审阅和排除歧义题的敏感性分析在 `reports/closeout/d/`。原冻结题目和官方标签保持不变。具体完成范围见 `reports/README.md`。

## 第二步：需要补跑时，评测一个模型

需要项目推理依赖和一张分配给自己的空闲 GPU。下例的 GPU 2 只是独立服务器上的示例，运行前换成实际分配的编号；集群已设置 `CUDA_VISIBLE_DEVICES` 时沿用调度器的设置。

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/eval_challenge.py \
  --model Qwen/Qwen3.5-2B \
  --name d_base \
  --data data/challenge/challenge_v1.jsonl \
  --out_dir results/d_onboarding \
  --max_tokens 512 \
  --max_model_len 2048 \
  --gpu_memory_utilization 0.8
```

首次运行会按需下载模型。已设置 `HF_HUB_OFFLINE=1` 时只读缓存；需要首次下载时先取消该离线设置。缓存位置由 `HF_HOME` 控制。

评测训练后的模型，把 `--model` 换成 Hugging Face 权重目录，并给每次实验独立的 `--name`。正式比较保持贪心生成、关闭 thinking、最多 512 token。默认使用 vLLM；`--backend hf` 可改用 Transformers。不要为某个方法单独改变生成设置再混入同一比较表。

首次调试可追加 `--limit 5`，这只有 10 个输入，会标记 `partial: true`。调试完成后用新的 `--name` 运行完整评测。中断后可以重跑原命令：完整且设置一致的结果会复用，不完整尝试会保存在输出目录的 `_attempts/` 中。

## 第三步：读结果

上述命令产生：

- `results/d_onboarding/d_base_challenge.jsonl`：每道题的模型原文、解析结果、金标准与得分。
- `results/d_onboarding/d_base_challenge.summary.json`：各条件的汇总。

先用下面的命令展开汇总：

```bash
python -m json.tool results/d_onboarding/d_base_challenge.summary.json
```

| 字段 | 怎么读 |
|---|---|
| `n_inputs`、`partial` | 完整实验应为 720、false |
| `by_variant` → `accuracy` | A：选对合理故事 |
| `by_variant` → `consistency` | C：选对故事，并指出不合理故事中的冲突句 |
| `by_variant` → `verif_strict` | V：前两项正确，且关键物体、属性和状态匹配标注 |
| `by_variant` → `accuracy_both_orders` | 同一道题交换 A/B 展示顺序后，两次是否都答对 |
| `paired_perturbations` → `change` | 改写或插入无关句后的分数变化 |
| `retained_given_original_correct` | 原题答对的输入中，变换后仍答对的比例 |
| `original_correct_denominator` | 保留率对应的原题答对数量 |
| `context_contrasts` → `accuracy_both_versions` | 同一场景的两个结尾是否都答对，分别按展示顺序统计 |
| `accuracy_both_versions_both_orders` | 两个结尾、两种展示顺序，四次是否全部答对 |

JSON 分数采用 0–1，例如 `0.85` 是 85%；`change: -0.05` 表示下降 5 个百分点。A/C/V 是逐层要求，不是三个互不相关的分数。报告保留率时同时写分母，避免把“原题只对了少量，但全部保留”误读成整体表现很好。

若已有正式计划中的模型结果，可生成跨方法汇总：

```bash
python scripts/analyze_challenge_results.py
cat results/formal/challenge_analysis/report_zh.txt
```

此脚本只接收 `experiments/formal_manifest.json` 规划的名称和模型。上面的 `d_base` 练习结果不会自动进入正式总表；可先单独读取 summary。所有完整比较使用同一份冻结语料，检查输入数量、哈希及生成设置后再纳入统计。仓库 `reports/` 保存历史结果快照，不作为本机新生成的评测结果自动汇入。

汇总目录中的文件：

- `aggregate_variants.csv`：分条件 A/C/V 及展示顺序稳定性。
- `aggregate_context.csv`：两个情境版本都正确、四次全部正确。
- `aggregate_retention.csv`：原题与变换后的差异、保留率及分母范围。
- `aggregate_runs.csv`：哪些运行完整、等待结果或未通过校验。
- `report_zh.txt`：中文说明。

CSV 使用百分数；变化量使用百分点。未完成项保持空值，不计成零。只有一次结果时没有重复间标准差；两次以上才计算样本标准差。

## 接手后具体做四件事

1. **完成真人复核。** 填写 `data/challenge/human_review.tsv` 的 `exactly_one_plausible`、`meaning_preserved`、`gold_correct`、`reviewer`、`decision`、`notes`。先检查 30 组新编题的两个版本，再检查原题与两种变换。检查一对故事是否恰好一段合理、变换是否保持含义、冲突编号及状态是否正确；不适用的项写 N/A。疑问写清理由并请另一位同学复核。已有程序检查和 AI 语义检查，真人复核仍待完成。
2. **整理模型比较表。** 先检查已有结果，只补跑缺失实验。逐项确认完整 720 输入、数据版本及生成设置一致。分别列出原题、改写、无关事件、新编情境的 A/C/V，保留每次重复与完成次数。
3. **制作两张核心图。** 第一张比较各方法在原题、改写、无关事件上的 V；第二张比较情境两个版本都答对的比例。配上保留率及分母，说明哪些方法更能适应故事变化。
4. **整理 12 个案例并写结果分析。** 各选 4 个改写、无关事件、情境变化案例，展示变化前后故事、标准答案、模型输出和原因。区分“故事选错”“冲突句编号错误”“物体或状态解释错误”，写入最终报告的泛化实验与错误分析部分。

## 数据维护约定

`challenge_v1.jsonl` 已冻结，真人复核记录写在 TSV 中，不原地改动模型已经评测过的故事。发现需更正的题时，记录原因，另建修订版本并重跑所有比较模型。原题 `221-C1` 对“未通电的烘干机中放衣物”的标注存在歧义，已有记录，复核时重点讨论。

想复现构建时，输出到新目录：

```bash
python scripts/build_challenge.py --out results/d_rebuild
python scripts/validate_challenge.py \
  --data results/d_rebuild/challenge_v1.jsonl \
  --out results/d_rebuild/validation.json
```

两条命令都可追加 `--source` 指定外部原始文件；已有复核表不会被重新清空。新题需配套更新 `manifest.json` 和评测使用的数据哈希记录，不能直接借用旧版本的冻结记录。

现有改写是保守的局部改写；无关事件明确发生在别处。新编情境题的冲突位置均为第 2、4 句，因此冲突定位本身比较容易。报告中应重点讨论答案、状态解释和两个情境版本都正确的表现，并保持新编题与开发集变换题分开。
