"""Audit historical and IPC-fixed challenge outputs, with shared sensitivity masks.

No model is loaded. Historical repeats and the three new seed-1 checks remain
separate cohorts. Scores are recomputed from raw outputs before aggregation.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
from collections import defaultdict

from analyze_challenge_results import expected_evaluations, validate_summary
from eval_challenge import basic_summary, frozen_corpus_hash
from trip_common import build_items, extract_json, score, split_thinking, well_formed

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("original", "paraphrase", "distractor", "context_contrast")
METRICS = ("accuracy", "consistency", "verif_strict")
METHODS = ("base", "answer", "conflict", "tiered", "sft", "sft_answer")
METHOD_ZH = {"base":"训练前", "answer":"答案奖励", "conflict":"答案+冲突奖励",
             "tiered":"完整解释奖励", "sft":"SFT", "sft_answer":"SFT后答案奖励"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_prediction_file(path, planned, corpus_sha, data):
    """Check provenance, all 720 IDs/orders, raw parsing and recomputed scores."""
    summary_path = path.with_name(path.stem + ".summary.json")
    summary = json.loads(summary_path.read_text())
    validate_summary(summary, planned["name"], planned, corpus_sha)
    if digest(path) != summary.get("predictions_sha256"):
        raise ValueError("Prediction file SHA256 differs from summary")
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    items = {(x["example_id"], x["swap"]): x for x in build_items(data, "full")}
    keys = [(r["example_id"], r["swap"]) for r in rows]
    if len(rows) != 720 or len(set(keys)) != 720 or set(keys) != set(items):
        raise ValueError("Requires exactly one prediction for every corpus ID and display order")
    examples = {r["example_id"]: r for r in data}
    for row, key in zip(rows, keys):
        example, item = examples[key[0]], items[key]
        _, answer = split_thinking(row["raw"])
        parsed = extract_json(answer)
        if parsed != row["pred"]:
            raise ValueError(f"Stored parse differs from raw text: {key}")
        recomputed = score(item, example, parsed)
        if any(recomputed[m] != row[m] for m in METRICS):
            raise ValueError(f"Stored score differs from recomputed score: {key}")
        if row["gold_letter"] != item["gold_letter"] or row["format_ok"] != well_formed(parsed):
            raise ValueError(f"Gold letter or format check differs: {key}")
        for field in ("variant", "source_id", "source_base_id", "group_id", "context_version"):
            if row.get(field) != example.get(field):
                raise ValueError(f"Prediction provenance differs: {key} {field}")
    for variant in VARIANTS:
        chosen = [r for r in rows if r["variant"] == variant]
        for metric in METRICS:
            if not math.isclose(sum(r[metric] for r in chosen)/len(chosen), summary["by_variant"][variant][metric], abs_tol=1e-12):
                raise ValueError(f"Summary score differs: {variant} {metric}")
    return rows, summary


def summarize_subset(rows):
    """Apply the same paired definitions after excluding whole story pairs."""
    variants = {variant: basic_summary([r for r in rows if r["variant"] == variant]) for variant in VARIANTS}
    context, all_orders = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["variant"] == "context_contrast":
            context[(row["group_id"], row["swap"])].append(row)
            all_orders[row["group_id"]].append(row)
    ctx = {"n_groups": len(all_orders), "n_group_order_units": len(context)}
    for metric in METRICS:
        ctx[metric + "_both_versions"] = (sum(len(v)==2 and all(x[metric] for x in v) for v in context.values()) / len(context)) if context else None
        ctx[metric + "_both_versions_both_orders"] = (sum(len(v)==4 and all(x[metric] for x in v) for v in all_orders.values()) / len(all_orders)) if all_orders else None
    originals = {(r["source_id"],r["swap"]): r for r in rows if r["variant"] == "original"}
    paired = {}
    for variant in ("paraphrase", "distractor"):
        pairs = [(originals[(r["source_id"],r["swap"])],r) for r in rows if r["variant"] == variant
                 and (r["source_id"],r["swap"]) in originals]
        paired[variant] = {"n_paired_inputs": len(pairs)}
        for metric in METRICS:
            correct = [(a,b) for a,b in pairs if a[metric]]
            paired[variant][metric] = {
                "change": sum(b[metric]-a[metric] for a,b in pairs)/len(pairs) if pairs else None,
                "both_correct": sum(a[metric] and b[metric] for a,b in pairs)/len(pairs) if pairs else None,
                "retained_given_original_correct": sum(b[metric] for a,b in correct)/len(correct) if correct else None,
                "original_correct_denominator": len(correct),
            }
    return {"n_inputs": len(rows), "by_variant": variants, "context_contrasts": ctx, "paired_perturbations": paired}


def percent(x):
    return None if x is None else 100*x


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or ["status"])
        writer.writeheader(); writer.writerows(rows)


def plot_new_models(runs, out):
    """Compare the three new checks; no error bars imply nonexistent repeats."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = {r["method"]:r for r in runs if r["cohort"] == "ipc_fixed_seed1"}
    if len(selected) != 3:
        return
    colors = {"answer":"#a5aebd", "conflict":"#5294c7", "tiered":"#e98938"}
    labels = {"answer":"Answer reward", "conflict":"Answer + conflict", "tiered":"Answer + conflict + state"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, mask, title in zip(axes, ("all", "exclude_label_ambiguity"),
                                ("All frozen examples", "Excluding 32 ambiguous source pairs")):
        for k, method in enumerate(("answer","conflict","tiered")):
            values = [100*selected[method]["subsets"][mask]["by_variant"][v]["verif_strict"] for v in VARIANTS]
            bars = ax.bar([i+(k-1)*.25 for i in range(4)], values, width=.23, color=colors[method], label=labels[method])
            ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, fontsize=9)
        ax.set_xticks(range(4), ["Original", "Paraphrase", "Distractor", "New context"])
        ax.set_title(title, fontsize=12)
        ax.set_axisbelow(True); ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Project explanation check passed (V, %)")
    axes[0].set_ylim(0, max(55, axes[0].get_ylim()[1]))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5,-.01))
    fig.suptitle("Explanations under changes to the story", fontsize=16)
    fig.text(.5,.90,"One training seed per method; the same story subset is used for all methods",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.88))
    fig.savefig(out/"ipc_fixed_challenge_v.png", dpi=180, bbox_inches="tight")
    fig.savefig(out/"ipc_fixed_challenge_v.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical_dir", type=Path, default=ROOT/"results/formal/challenge_eval")
    p.add_argument("--clean_dir", type=Path, default=ROOT/"results/formal/clean_challenge_eval")
    p.add_argument("--out_dir", type=Path, default=ROOT/"results/formal/closeout_d")
    p.add_argument("--skip_plot", action="store_true")
    args = p.parse_args()
    review_path = args.out_dir/"review_summary.json"
    review = json.loads(review_path.read_text())
    if digest(args.out_dir/"assistant_review.tsv") != review["assistant_review_sha256"]:
        raise ValueError("Item-level review changed after its sensitivity masks were recorded")
    data_path = ROOT/"data/challenge/challenge_v1.jsonl"
    corpus_sha = frozen_corpus_hash(data_path, ROOT/"experiments/challenge_frozen.json")
    if corpus_sha != review["corpus_sha256"]:
        raise ValueError("Review is for a different corpus")
    data = [json.loads(s) for s in data_path.read_text().splitlines()]
    plans = []
    for name, planned in expected_evaluations(ROOT/"experiments/formal_manifest.json").items():
        plans.append(dict(planned, name=name, cohort="historical", directory=args.historical_dir))
    for method in ("answer", "conflict", "tiered"):
        name = f"ipc_check_{method}_s1"
        plans.append({"name":name, "method":method, "cohort":"ipc_fixed_seed1", "directory":args.clean_dir,
                      "model":str(ROOT/"checkpoints"/name/"hf_step200")})
    runs, audits, run_rows, context_rows, retention_rows, sensitivity_rows = [], [], [], [], [], []
    for plan in plans:
        path = plan["directory"]/(plan["name"]+"_challenge.jsonl")
        audit = {k:plan[k] for k in ("name","method","cohort","model")}
        audit["prediction_path"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        if not path.exists() or not path.with_name(path.stem+".summary.json").exists():
            audit["status"] = "pending"; audits.append(audit); continue
        try:
            rows, stored = audit_prediction_file(path, plan, corpus_sha, data)
        except (ValueError,KeyError,TypeError,AssertionError) as exc:
            audit.update(status="invalid", reason=str(exc)); audits.append(audit); continue
        audit.update(status="complete", n_inputs=len(rows), predictions_sha256=digest(path),
                     raw_parse_and_score_recheck="passed", corpus_sha256=corpus_sha)
        audits.append(audit)
        run = {k:plan[k] for k in ("name","method","cohort","model")}
        subsets = {}
        for mask, excluded in review["sensitivity_masks"].items():
            selected = [r for r in rows if r["example_id"] not in set(excluded)]
            subsets[mask] = summarize_subset(selected)
        flagged = set(review["flagged_pair_ids"])
        subsets["flagged_only"] = summarize_subset([r for r in rows if r["example_id"] in flagged])
        run["subsets"] = subsets; runs.append(run)
        for mask, summary in subsets.items():
            common = {"cohort":run["cohort"], "name":run["name"], "method":run["method"], "subset":mask}
            for variant, values in summary["by_variant"].items():
                result = dict(common, variant=variant, n_inputs=values["n_inputs"], n_pairs=values["n_pairs"], units="percent")
                result.update({m:percent(values[m]) for m in METRICS})
                result.update({m+"_both_orders":percent(values[m+"_both_orders"]) for m in METRICS})
                run_rows.append(result)
                if mask in ("exclude_label_ambiguity", "exclude_all_review_flags"):
                    before = subsets["all"]["by_variant"][variant]
                    change = dict(common, variant=variant, n_inputs_all=before["n_inputs"], n_inputs_retained=values["n_inputs"], units="percentage_points")
                    change.update({m+"_filtered_minus_all":percent(values[m]-before[m]) for m in METRICS})
                    sensitivity_rows.append(change)
            ctx = summary["context_contrasts"]
            context_rows.append(dict(common,n_groups=ctx["n_groups"],units="percent",
                **{key:percent(value) for key,value in ctx.items() if not key.startswith("n_")}))
            for variant, pairs in summary["paired_perturbations"].items():
                for metric in METRICS:
                    values = pairs[metric]
                    retention_rows.append(dict(common,variant=variant,metric=metric,n_paired_inputs=pairs["n_paired_inputs"],
                        original_correct_denominator=values["original_correct_denominator"],
                        change_pp=percent(values["change"]),both_correct_percent=percent(values["both_correct"]),
                        retained_given_original_correct_percent=percent(values["retained_given_original_correct"])))
    grouped = defaultdict(list)
    for row in run_rows:
        grouped[(row["cohort"],row["method"],row["subset"],row["variant"])].append(row)
    method_rows = []
    for (cohort,method,subset,variant), values in grouped.items():
        result = dict(cohort=cohort,method=method,subset=subset,variant=variant,n_repeats=len(values),
                      n_inputs_per_repeat=values[0]["n_inputs"],units="percent")
        for metric in METRICS:
            defined = [v[metric] for v in values if v[metric] is not None]
            result[metric+"_mean"] = statistics.mean(defined) if defined else None
            result[metric+"_sample_sd"] = statistics.stdev(defined) if len(defined)>1 else None
        method_rows.append(result)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("run_comparison.csv",run_rows),("method_comparison.csv",method_rows),
                           ("context_comparison.csv",context_rows),("retention_comparison.csv",retention_rows),
                           ("sensitivity_comparison.csv",sensitivity_rows),("input_audit.csv",audits)):
        write_csv(args.out_dir/filename, rows)
    result = {"generated_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"corpus_sha256":corpus_sha,
              "review_summary_sha256":digest(review_path),"expected_runs":len(plans),
              "completed_runs":len(runs),"input_audits":audits,"runs":runs,
              "human_review_completed":False,
              "status":"complete" if len(runs)==len(plans) else "partial",
              "cohort_note":"Historical 16 evaluations are not IPC-fixed repeats. New checks use seed1 only; do not claim clean three-seed validation."}
    (args.out_dir/"comparison.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    if not args.skip_plot:
        plot_new_models(runs,args.out_dir)
    lines = ["D收尾：历史结果、新IPC隔离检查与语义敏感性", "",
             f'已校验 {len(runs)}/{len(plans)} 份完整720输入预测；核对语料/预测哈希、每题双顺序、从raw重新解析与评分。',
             "历史16模型单列，不能当成IPC修复后的三种子重复。新增仅答案/答案+冲突/完整解释三条seed1检查。",
             f'360对均已有逐条AI语义意见：100原题中{review["source_pairs_flagged"]}对建议复核，传播到三种版本共{review["flagged_pairs"]}对。',
             f'其中合理性歧义{review["source_label_ambiguities"]}个来源（{len(review["label_ambiguity_pair_ids"])}对）；其余为状态或冲突对标注疑点。',
             "官方标签不变；‘建议复核’不表示已确认官方错误。真人复核仍待完成。", "", "历史模型（单列保留；原题/改写/干扰/新情境 V，百分比）："]
    historical = {(r["method"],r["variant"]):r for r in method_rows if r["cohort"]=="historical" and r["subset"]=="all"}
    for method in METHODS:
        if (method,"original") not in historical:continue
        values = [historical[(method,variant)] for variant in VARIANTS]
        rendered = [f'{v["verif_strict_mean"]:.2f}' + (f'±{v["verif_strict_sample_sd"]:.2f}' if v["verif_strict_sample_sd"] is not None else "") for v in values]
        lines.append(f'{METHOD_ZH[method]}（{values[0]["n_repeats"]}次）：'+" / ".join(rendered)+"。")
    lines.extend(["以上历史RL重复不构成IPC修复后的三种子证据，不能与下面新seed1合并计算重复均值。", "", "新IPC隔离检查（全部题；V为百分比）："])
    for run in runs:
        if run["cohort"] != "ipc_fixed_seed1":continue
        all_s = run["subsets"]["all"]
        values = [100*all_s["by_variant"][v]["verif_strict"] for v in VARIANTS]
        filtered = run["subsets"]["exclude_label_ambiguity"]
        fv = [100*filtered["by_variant"][v]["verif_strict"] for v in VARIANTS]
        ctx = all_s["context_contrasts"]
        lines.append(f'{METHOD_ZH[run["method"]]}：原题/改写/干扰/新情境 V = '+" / ".join(f"{v:.2f}" for v in values)+"。")
        lines.append("  排除合理性歧义后 V = "+" / ".join(f"{v:.2f}" for v in fv)+"；原题/改写/干扰各136输入，情境仍120输入。")
        lines.append(f'  两个情境都完整正确 {100*ctx["verif_strict_both_versions"]:.2f}%；两个情境且两种顺序均完整正确 {100*ctx["verif_strict_both_versions_both_orders"]:.2f}%。')
    lines.extend(["", "敏感性表还给出排除全部37个来源标记后的结果（原题/改写/干扰各126输入；情境120）。",
                  "flagged_only单列被标记题，未与未标记题混淆；同一来源的原题、改写、干扰始终一起处理。",
                  "新增完整解释奖励若优于答案奖励，支持本次seed1检查中的解释改善；不能据此断言所有种子均成立。",
                  "新编情境题冲突位置固定为[2,4]；两个版本完整正确率更能反映对情节变化的适应。",
                  "CSV分数为百分数，差异为百分点；单次新模型没有重复间标准差。缺失结果保持pending，不填0。"])
    (args.out_dir/"results_report_zh.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps({"completed":len(runs),"expected":len(plans),"status":result["status"],"out_dir":str(args.out_dir)},ensure_ascii=False))
    if any(a["status"]=="invalid" for a in audits):
        raise SystemExit("At least one prediction file failed integrity checks; see input_audit.csv")


if __name__ == "__main__":
    main()
