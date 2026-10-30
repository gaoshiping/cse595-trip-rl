"""Aggregate completed frozen-corpus evaluations without treating pending jobs as zero.

Uses only standard-library modules, so the progress watcher can call it while
GPU jobs are running. Reports repeat-level means and sample standard deviations.
"""
import argparse
import csv
import datetime as dt
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["base", "answer", "conflict", "tiered", "sft", "sft_answer"]
METHOD_ZH = {"base":"训练前", "answer":"答案奖励", "conflict":"答案加冲突奖励",
             "tiered":"完整解释奖励", "sft":"SFT", "sft_answer":"SFT 后答案奖励"}
VARIANTS = {"original":200, "paraphrase":200, "distractor":200, "context_contrast":120}
VARIANT_ZH = {"original":"原题", "paraphrase":"局部改写", "distractor":"无关事件", "context_contrast":"新编情境题"}
METRICS = ["accuracy", "consistency", "verif_strict"]


def atomic_json(path, value):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    temp.replace(path)


def expected_evaluations(manifest_path):
    """Read planned names/models without depending on a machine's Python path."""
    manifest=json.loads(manifest_path.read_text())
    result={}
    for job in manifest["jobs"]:
        command=job.get("command",[])
        if not any(str(x).endswith("eval_challenge.py") for x in command):
            continue
        name=command[command.index("--name")+1]
        model=command[command.index("--model")+1]
        if name=="base":method="base"
        else:
            match=re.fullmatch(r"(answer|conflict|tiered|sft|sft_answer)_s(\d+)",name)
            if not match:raise ValueError(f"Cannot assign planned challenge run to method: {name}")
            method=match.group(1)
        if name in result:raise ValueError(f"Duplicate challenge run: {name}")
        result[name]={"method":method,"model":model,"job_id":job["id"]}
    if not result:raise ValueError("No challenge evaluations found in experiment manifest")
    return result


def model_identity(reference):
    """Normalize local repository paths while leaving Hub model IDs untouched."""
    reference = str(reference)
    path = Path(reference).expanduser()
    local = (path.is_absolute() or reference.startswith(("./", "../", "~/"))
             or path.parts[:1] in (("checkpoints",), ("outputs",))
             or (ROOT / path).is_dir())
    if local:
        return ("local", str((path if path.is_absolute() else ROOT / path).resolve()))
    return ("hub", reference)


def probability(value, label, allow_none=False, signed=False):
    if value is None and allow_none:return
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
        raise ValueError(f"{label} is not a finite number")
    if not (-1 if signed else 0)<=value<=1:
        raise ValueError(f"{label} outside its valid range")


def validate_summary(summary, name, planned, corpus_sha):
    """Exclude incomplete runs or settings that cannot be compared fairly."""
    if summary.get("status")!="complete":raise ValueError("summary status is not complete")
    if summary.get("name")!=name:raise ValueError("name does not match file/plan")
    if model_identity(summary.get("model"))!=model_identity(planned["model"]):
        raise ValueError("model differs from planned checkpoint")
    if summary.get("n_inputs")!=720:raise ValueError("requires all 720 challenge inputs")
    if summary.get("partial") is not False:raise ValueError("partial or unmarked evaluation")
    if summary.get("corpus_sha256")!=corpus_sha:raise ValueError("frozen corpus SHA256 mismatch")
    if summary.get("max_tokens")!=512 or summary.get("greedy") is not True:
        raise ValueError("requires matched greedy 512-token decoding")
    for kind,n in VARIANTS.items():
        section=summary["by_variant"][kind]
        if section["n_inputs"]!=n or section["n_pairs"]!=n//2:
            raise ValueError(f"wrong sample count for {kind}")
        for metric in METRICS+["format_ok","accuracy_both_orders","verif_strict_both_orders"]:
            probability(section[metric],f"{kind}.{metric}")
    ctx=summary["context_contrasts"]
    if ctx["n_groups"]!=30 or ctx["n_group_order_units"]!=60:
        raise ValueError("incomplete context groups")
    for metric in METRICS:
        for suffix in ("both_versions","both_versions_both_orders"):
            probability(ctx[f"{metric}_{suffix}"],f"context.{metric}_{suffix}")
    for kind in ("paraphrase","distractor"):
        section=summary["paired_perturbations"][kind]
        if section["n_paired_inputs"]!=200:raise ValueError(f"incomplete paired {kind} comparisons")
        for metric in METRICS:
            values=section[metric]
            denom=values["original_correct_denominator"]
            if not isinstance(denom,int) or isinstance(denom,bool) or not 0<=denom<=200:
                raise ValueError("invalid conditional retention denominator")
            probability(values["change"],"paired change",signed=True)
            probability(values["both_correct"],"paired both_correct")
            probability(values["retained_given_original_correct"],"conditional retention",allow_none=denom==0)
            if denom==0 and values["retained_given_original_correct"] is not None:
                raise ValueError("zero denominator must have null conditional retention")


def repeat_stats(values):
    """Use sample SD across completed repeats; missing results stay undefined."""
    defined=[v for v in values if v is not None]
    return {"n_values":len(defined),
            "mean":100*statistics.mean(defined) if defined else None,
            "sd":100*statistics.stdev(defined) if len(defined)>1 else None}


def aggregate(input_dir, expected, corpus_sha):
    """Summarize completed planned runs, preserving pending and invalid statuses."""
    runs=[]
    valid_by_method=defaultdict(list)
    expected_counts={m:sum(p["method"]==m for p in expected.values()) for m in METHODS}
    for name,planned in expected.items():
        path=input_dir/(name+"_challenge.summary.json")
        record={"name":name,"method":planned["method"],"summary_path":str(path),"status":"pending"}
        if path.exists():
            try:
                summary=json.loads(path.read_text())
                validate_summary(summary,name,planned,corpus_sha)
            except (ValueError,KeyError,TypeError,OSError) as error:
                record.update(status="invalid",reason=str(error))
            else:
                record["status"]="complete"
                valid_by_method[planned["method"]].append(summary)
        runs.append(record)
    unexpected=[str(p) for p in input_dir.glob("*_challenge.summary.json")
                if p.name.removesuffix("_challenge.summary.json") not in expected]
    variant_rows,context_rows,retention_rows=[],[],[]
    method_status={}
    for method in METHODS:
        expected_n=expected_counts[method]
        if not expected_n:continue
        summaries=valid_by_method[method]
        n=len(summaries)
        status="complete" if n==expected_n else "partial" if n else "pending"
        method_status[method]={"completed":n,"expected":expected_n,"status":status}
        common={"method":method,"status":status,"n_completed":n,"n_expected":expected_n}
        for kind in VARIANTS:
            for metric in METRICS+["format_ok","accuracy_both_orders","verif_strict_both_orders"]:
                values=[s["by_variant"][kind][metric] for s in summaries]
                variant_rows.append(dict(common,variant=kind,metric=metric,units="percent",
                                         **repeat_stats(values)))
        for metric in METRICS:
            for suffix in ("both_versions","both_versions_both_orders"):
                key=f"{metric}_{suffix}"
                context_rows.append(dict(common,metric=key,units="percent",
                                         **repeat_stats([s["context_contrasts"][key] for s in summaries])))
        for kind in ("paraphrase","distractor"):
            for metric in METRICS:
                denominators=[s["paired_perturbations"][kind][metric]["original_correct_denominator"] for s in summaries]
                for measure in ("change","both_correct","retained_given_original_correct"):
                    values=[s["paired_perturbations"][kind][metric][measure] for s in summaries]
                    retention_rows.append(dict(common,variant=kind,metric=metric,measure=measure,
                        units="percentage_points" if measure=="change" else "percent",
                        original_correct_denominator_min=min(denominators) if denominators else None,
                        original_correct_denominator_max=max(denominators) if denominators else None,
                        **repeat_stats(values)))
    n_valid=sum(r["status"]=="complete" for r in runs)
    return {"status":"complete" if n_valid==len(expected) else "partial" if n_valid else "pending",
            "completed_runs":n_valid,"expected_runs":len(expected),
            "pending_runs":sum(r["status"]=="pending" for r in runs),
            "invalid_runs":sum(r["status"]=="invalid" for r in runs),
            "corpus_sha256":corpus_sha,"method_status":method_status,"runs":runs,
            "unexpected_summaries_excluded":unexpected,
            "variants":variant_rows,"context_contrasts":context_rows,"perturbation_retention":retention_rows,
            "conventions":["Means use only valid completed repeats; pending/invalid runs are never assigned zero.",
                           "SD is sample standard deviation across repeats; it is null when fewer than two values exist.",
                           "Conditional retention is null when the original-correct denominator is zero.",
                           "Rates are percentages; paired changes are percentage points.",
                           "Synthetic context cases are reported separately; human review remains pending."]}


def format_score(row):
    if row["mean"] is None:
        return "等待结果" if row["n_completed"]==0 else "未定义（原题正确数为 0）"
    if row["sd"] is None:return f'{row["mean"]:.1f}%（仅 {row["n_values"]} 次，无标准差）'
    return f'{row["mean"]:.1f}% ± {row["sd"]:.1f} 个百分点'


def chinese_report(result):
    lines=["D：故事变化评测汇总", "",
           f'已纳入 {result["completed_runs"]}/{result["expected_runs"]} 次完整评测；'
           f'{result["pending_runs"]} 次等待结果，{result["invalid_runs"]} 次校验未通过。']
    if result["status"]!="complete":
        lines.append("当前汇总尚未完成全部比较。以下均值仅来自已完成的重复，未完成项不记为 0。")
    else:
        lines.append("计划中的挑战集模型评测均已完成；数据的人工复核状态仍为待完成。")
    lines.extend(["分数为百分比；± 为重复运行之间的样本标准差（百分点），不是置信区间。",
                  "训练前只有一次评测；其他方法计划各三次。原题、改写、无关事件各 200 个输入，新编情境题 120 个输入。", ""])
    var_index={(r["method"],r["variant"],r["metric"]):r for r in result["variants"]}
    ctx_index={(r["method"],r["metric"]):r for r in result["context_contrasts"]}
    retention_index={(r["method"],r["variant"],r["metric"],r["measure"]):r for r in result["perturbation_retention"]}
    for method in METHODS:
        if method not in result["method_status"]:continue
        status=result["method_status"][method]
        lines.append(f'{METHOD_ZH[method]}：已完成 {status["completed"]}/{status["expected"]} 次')
        if status["completed"]==0:
            lines.extend(["  等待完整有效结果。", ""])
            continue
        for variant in VARIANTS:
            a=format_score(var_index[(method,variant,"accuracy")])
            v=format_score(var_index[(method,variant,"verif_strict")])
            lines.append(f"  {VARIANT_ZH[variant]}：答案 {a}；答案与完整解释 {v}。")
        a=format_score(ctx_index[(method,"accuracy_both_versions")])
        v=format_score(ctx_index[(method,"verif_strict_both_versions")])
        lines.append(f"  两个情境版本都正确：答案 {a}；答案与完整解释 {v}。")
        for variant in ("paraphrase","distractor"):
            row=retention_index[(method,variant,"verif_strict","retained_given_original_correct")]
            lines.append(f'  原题完整正确后，{VARIANT_ZH[variant]}仍完整正确：{format_score(row)}；'
                         f'各次原题正确输入数 {row["original_correct_denominator_min"]}-{row["original_correct_denominator_max"]}。')
        lines.append("")
    invalid=[r for r in result["runs"] if r["status"]=="invalid"]
    if invalid:
        lines.append("未纳入统计的文件：")
        lines.extend(f'  {r["name"]}：{r["reason"]}' for r in invalid)
    lines.extend(["", "数据说明：100 对开发集样本来自 54 个底层故事；逐次评测文件中的区间按底层故事分组抽样。",
                  "新编情境题使用固定冲突位置 [2,4]，应重点看答案、状态和两个版本都正确的表现。",
                  "本表不把合成题与原开发集题混成一个总分。AI 复核已完成，人工复核待完成。"])
    return "\n".join(lines)+"\n"


def write_csv(path, rows):
    temp=path.with_suffix(path.suffix+".tmp")
    with temp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["method","status"])
        writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input_dir",type=Path,default=ROOT/"results/formal/challenge_eval")
    p.add_argument("--out_dir",type=Path,default=ROOT/"results/formal/challenge_analysis")
    p.add_argument("--manifest",type=Path,default=ROOT/"experiments/formal_manifest.json")
    p.add_argument("--frozen_marker",type=Path,default=ROOT/"experiments/challenge_frozen.json")
    args=p.parse_args()
    frozen=json.loads(args.frozen_marker.read_text())
    expected=expected_evaluations(args.manifest)
    result=aggregate(args.input_dir,expected,frozen["frozen_sha256"])
    result["generated_at_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
    args.out_dir.mkdir(parents=True,exist_ok=True)
    for key,filename in (("variants","aggregate_variants.csv"),("context_contrasts","aggregate_context.csv"),
                         ("perturbation_retention","aggregate_retention.csv"),("runs","aggregate_runs.csv")):
        # Run records can have an extra reason column on invalid files.
        rows=result[key]
        if key=="runs":rows=[dict(r,reason=r.get("reason","")) for r in rows]
        write_csv(args.out_dir/filename,rows)
    atomic_json(args.out_dir/"aggregate_report.json",result)
    text=args.out_dir/"report_zh.txt"
    temp=text.with_suffix(".txt.tmp");temp.write_text(chinese_report(result));temp.replace(text)
    print(json.dumps({"status":result["status"],"completed":result["completed_runs"],
                      "expected":result["expected_runs"],"invalid":result["invalid_runs"],
                      "report":str(text)},ensure_ascii=False))


if __name__=="__main__":
    main()
