#!/usr/bin/env python3
"""Audit and summarize the 16 final challenge evaluations, without inference.

Only the final manifest's clean RL checkpoints, original SFT checkpoints and
base model are eligible. Missing repeats remain pending, never numeric zeros.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import statistics

from analyze_challenge_closeout import (
    METRICS, METHODS, VARIANTS, audit_prediction_file, digest, summarize_subset,
    write_csv,
)
from eval_challenge import frozen_corpus_hash

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"base": "Base", "answer": "Answer reward", "conflict": "Answer + conflict",
          "tiered": "Full explanation", "sft": "SFT", "sft_answer": "SFT + answer reward"}
SUBSETS = ("all", "exclude_label_ambiguity", "exclude_all_review_flags", "flagged_only")


def registry():
    """Names identify the final cohort; older RL runs cannot enter by accident."""
    return [{"name": "base", "method": "base", "seed": 0}] + [
        {"name": f"{'formal' if method == 'sft' else 'ipc_check'}_{method}_s{seed}",
         "method": method, "seed": seed}
        for method in METHODS if method != "base" for seed in (1, 2, 3)
    ]


def expected_evaluations(manifest_path):
    """Match every planned challenge job to the fixed 16-model comparison."""
    wanted = {r["name"]: r for r in registry()}
    found = {}
    for job in json.loads(manifest_path.read_text())["jobs"]:
        command = job.get("command", [])
        if not any(str(x).endswith("eval_challenge.py") for x in command):
            continue
        name = command[command.index("--name") + 1]
        if name not in wanted:
            raise ValueError(f"Unexpected challenge model in final manifest: {name}")
        if name in found:
            raise ValueError(f"Duplicate challenge job for {name}")
        found[name] = dict(wanted[name], model=command[command.index("--model") + 1],
                           job_id=job["id"])
    if set(found) != set(wanted):
        raise ValueError(f"Final manifest must plan all 16 models; missing {sorted(set(wanted)-set(found))}")
    return [found[r["name"]] for r in registry()]


def repeat_stats(values):
    """Report seed-level sample SD; an undefined conditional rate stays null."""
    defined = [v for v in values if v is not None]
    return {"n_defined": len(defined),
            "mean": statistics.mean(defined) if defined else None,
            "sample_sd": statistics.stdev(defined) if len(defined) > 1 else None}


def grouped_rows(runs):
    """Build variant, context and paired-retention tables for all fixed masks."""
    variants, contexts, retention = [], [], []
    for method in METHODS:
        rr = [r for r in runs if r["method"] == method]
        n_expected = 1 if method == "base" else 3
        for subset in SUBSETS:
            common = dict(method=method, subset=subset, n_repeats=len(rr),
                          expected_repeats=n_expected,
                          status="complete" if len(rr) == n_expected else "pending",
                          units="percent")
            for variant in VARIANTS:
                values = [r["subsets"][subset]["by_variant"][variant] for r in rr]
                row = dict(common, variant=variant,
                           n_inputs_per_repeat=values[0]["n_inputs"] if values else None)
                for metric in METRICS:
                    for suffix in ("", "_both_orders"):
                        stats = repeat_stats([v[metric+suffix] for v in values])
                        row.update({metric+suffix+"_"+k: (100*v if k != "n_defined" and v is not None else v)
                                    for k,v in stats.items()})
                variants.append(row)
            values = [r["subsets"][subset]["context_contrasts"] for r in rr]
            row = dict(common, n_groups_per_repeat=values[0]["n_groups"] if values else None,
                       n_group_order_units_per_repeat=values[0]["n_group_order_units"] if values else None)
            for metric in METRICS:
                for suffix in ("_both_versions", "_both_versions_both_orders"):
                    stats = repeat_stats([v[metric+suffix] for v in values])
                    row.update({metric+suffix+"_"+k: (100*v if k != "n_defined" and v is not None else v)
                                for k,v in stats.items()})
            contexts.append(row)
            for variant in ("paraphrase", "distractor"):
                values = [r["subsets"][subset]["paired_perturbations"][variant] for r in rr]
                for metric in METRICS:
                    row = dict(common, variant=variant, metric=metric,
                               n_paired_inputs_per_repeat=values[0]["n_paired_inputs"] if values else None,
                               original_correct_denominators=json.dumps([
                                   v[metric]["original_correct_denominator"] for v in values]))
                    for field in ("change", "both_correct", "retained_given_original_correct"):
                        stats = repeat_stats([v[metric][field] for v in values])
                        row.update({field+"_"+k: (100*v if k != "n_defined" and v is not None else v)
                                    for k,v in stats.items()})
                    retention.append(row)
    return variants, contexts, retention


def pct_cell(row, metric):
    mean = row[metric+"_mean"]
    if mean is None:
        return "--"
    sd = row[metric+"_sample_sd"]
    return f"{mean:.1f}" + (rf" $\pm$ {sd:.1f}" if sd is not None else "")


def write_paper_outputs(out, variants, contexts, retention, n_complete):
    """Generate paper tables from audited data, including visible completeness."""
    out.mkdir(parents=True, exist_ok=True)
    lookup = {(r["method"],r["subset"],r["variant"]):r for r in variants}
    ctx = {(r["method"],r["subset"]):r for r in contexts}
    table = [r"\begin{table*}[t]", r"\centering\small",
             r"\begin{tabular}{lcrrrrr}\toprule",
             r"Method & Runs & Original & Paraphrase & Distractor & New context & Both contexts \\",
             r"\midrule"]
    for method in METHODS:
        row = lookup[(method,"all","original")]
        cells = [LABELS[method],f"{row['n_repeats']}/{row['expected_repeats']}"]
        cells += [pct_cell(lookup[(method,"all",v)],"verif_strict") for v in VARIANTS]
        cells += [pct_cell(ctx[(method,"all")],"verif_strict_both_versions")]
        table.append(" & ".join(cells) + r" \\")
    table += [r"\bottomrule\end{tabular}",
              r"\caption{Challenge explanation correctness ($V$, \%). Means and sample standard deviations are over training seeds; the base model is evaluated once. Original, paraphrase and distractor columns each contain 200 displayed inputs; new context contains 120. Both contexts requires success on both continuations in a group at one display order (60 units). Runs shows available/expected evaluations; missing runs are not zeros. "
              + f"Audit status: {n_complete}/16 complete." + r"}\label{tab:challenge-final}",r"\end{table*}"]
    (out/"d_results.tex").write_text("\n".join(table)+"\n")
    sensitivity = [r"\begin{table*}[t]\centering\small",
                   r"\begin{tabular}{llrrrr}\toprule",
                   r"Method & Subset & Original $V$ & Paraphrase $V$ & Distractor $V$ & Runs \\",r"\midrule"]
    for method in METHODS:
        for subset,label in (("all","All"),("exclude_label_ambiguity","Without 32 ambiguous sources"),
                             ("exclude_all_review_flags","Without all 37 flagged sources")):
            row=lookup[(method,subset,"original")]
            cells=[LABELS[method],label]+[pct_cell(lookup[(method,subset,v)],"verif_strict")
                                       for v in VARIANTS[:3]]+[f"{row['n_repeats']}/{row['expected_repeats']}"]
            sensitivity.append(" & ".join(cells)+r" \\")
    sensitivity += [r"\bottomrule\end{tabular}",
        r"\caption{Sensitivity to AI-flagged source annotations. Entries are percentages (mean $\pm$ sample SD where available). Each original/paraphrase/distractor column has 200, 136 and 126 inputs in the three subsets, respectively. Labels and primary results are unchanged. Synthetic context examples are not removed.}\label{tab:challenge-sensitivity}\end{table*}"]
    (out/"d_sensitivity.tex").write_text("\n".join(sensitivity)+"\n")
    lines = [f"The final challenge comparison currently contains {n_complete} of 16 planned evaluations. "
             + ("All three training seeds are available for each trained method." if n_complete == 16 else
                "The table is provisional; absent evaluations are shown as missing rather than counted as failures.")]
    tiered = lookup[("tiered","all","original")]
    if tiered["n_repeats"]:
        values = ", ".join(pct_cell(lookup[("tiered","all",v)],"verif_strict")+r"\%" for v in VARIANTS)
        both = ctx[("tiered","all")]
        lines.append("With full-explanation rewards, $V$ is "+values+
                     " on originals, paraphrases, distractors and new contexts, respectively. "
                     "Both-context success is "+pct_cell(both,"verif_strict_both_versions")+r"\%, "
                     "and requiring both contexts in both display orders gives "+
                     pct_cell(both,"verif_strict_both_versions_both_orders")+r"\%. "
                     + ("These are three-seed estimates." if tiered["n_repeats"]==3 else
                        f"These estimates currently use {tiered['n_repeats']} of the three planned seeds."))
        retained = [next(r for r in retention if (r["method"],r["subset"],r["variant"],r["metric"]) ==
                        ("tiered","all",v,"verif_strict")) for v in ("paraphrase","distractor")]
        if all(r["retained_given_original_correct_mean"] is not None for r in retained):
            values = [pct_cell(r,"retained_given_original_correct") + r"\%" for r in retained]
            lines.append("Among originally verified explanations, full-explanation reward retains " +
                         values[0] + " after paraphrasing and " + values[1] + " after insertion. " +
                         "Retention is averaged across seeds with a nonzero original-success denominator; " +
                         "the per-seed denominators are included in the accompanying result files.")
        filtered = lookup[("tiered","exclude_label_ambiguity","original")]
        strict_filtered = lookup[("tiered","exclude_all_review_flags","original")]
        lines.append("For this method, original-story $V$ changes from " +
                     pct_cell(tiered,"verif_strict") + r"\% to " +
                     pct_cell(filtered,"verif_strict") + r"\% when the 32 ambiguous sources are excluded, " +
                     "and to " + pct_cell(strict_filtered,"verif_strict") +
                     r"\% when all 37 review flags are excluded. The context subset is unchanged.")
    (out/"d_findings.tex").write_text("\n\n".join(lines)+"\n")


def plot_results(out, variants):
    """Plot every available method; an empty group stays empty, not at zero."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11,4.5))
    colors = ("#969b9c", "#bc7163", "#5196b7", "#de9c3c", "#588760", "#8776aa")
    for k,method in enumerate(METHODS):
        rr = [next(r for r in variants if (r["method"],r["subset"],r["variant"])==(method,"all",v)) for v in VARIANTS]
        if not rr[0]["n_repeats"]:
            continue
        means = [r["verif_strict_mean"] for r in rr]
        sd = [r["verif_strict_sample_sd"] or 0 for r in rr]
        ax.bar([i+(k-2.5)*.13 for i in range(4)],means,.12,yerr=sd,capsize=2,color=colors[k],
               label=f"{LABELS[method]} ({rr[0]['n_repeats']}/{rr[0]['expected_repeats']})")
    ax.set_xticks(range(4),["Original","Paraphrase","Distractor","New context"])
    ax.set_ylabel("Explanation check passed (V, %)")
    ax.set_ylim(bottom=0); ax.set_axisbelow(True); ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    if ax.containers:
        ax.legend(ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.23),fontsize=9)
    fig.tight_layout()
    for suffix in ("pdf","png"):
        fig.savefig(out/f"challenge_v.{suffix}",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=ROOT/"experiments/final_manifest.json")
    p.add_argument("--input_dir",type=Path,default=ROOT/"results/final/challenge_eval")
    p.add_argument("--out_dir",type=Path,default=ROOT/"results/final/challenge_analysis")
    p.add_argument("--review_dir",type=Path,default=ROOT/"results/formal/closeout_d")
    p.add_argument("--paper_dir",type=Path,default=ROOT/"final_paper/generated")
    p.add_argument("--require-complete",action="store_true")
    p.add_argument("--skip_plot",action="store_true")
    args=p.parse_args()
    plans=expected_evaluations(args.manifest)
    data_path=ROOT/"data/challenge/challenge_v1.jsonl"
    sha=frozen_corpus_hash(data_path,ROOT/"experiments/challenge_frozen.json")
    data=[json.loads(s) for s in data_path.read_text().splitlines() if s.strip()]
    review_path=args.review_dir/"review_summary.json"
    review=json.loads(review_path.read_text())
    if sha!=review["corpus_sha256"] or digest(args.review_dir/"assistant_review.tsv")!=review["assistant_review_sha256"]:
        raise ValueError("Frozen corpus or item-level review hash differs from sensitivity-mask provenance")
    runs,audits=[],[]
    for plan in plans:
        path=args.input_dir/(plan["name"]+"_challenge.jsonl")
        audit=dict(plan,prediction_path=str(path),status="pending")
        if not path.exists() or not path.with_name(path.stem+".summary.json").exists():
            audits.append(audit);continue
        try:
            rows,stored=audit_prediction_file(path,plan,sha,data)
            all_summary=summarize_subset(rows)
            for key in ("context_contrasts","paired_perturbations"):
                if all_summary[key]!=stored[key]:
                    raise ValueError(f"Recomputed {key} differs from saved summary")
        except (ValueError,KeyError,TypeError,AssertionError,OSError) as exc:
            audit.update(status="invalid",reason=str(exc));audits.append(audit);continue
        subsets={}
        for subset,excluded in review["sensitivity_masks"].items():
            excluded=set(excluded)
            subsets[subset]=summarize_subset([r for r in rows if r["example_id"] not in excluded])
        flagged=set(review["flagged_pair_ids"])
        subsets["flagged_only"]=summarize_subset([r for r in rows if r["example_id"] in flagged])
        audit.update(status="complete",n_inputs=len(rows),predictions_sha256=digest(path),
                     summary_sha256=digest(path.with_name(path.stem+".summary.json")),
                     raw_parse_and_score_recheck="passed",corpus_sha256=sha)
        audits.append(audit);runs.append(dict(plan,subsets=subsets))
    variants,contexts,retention=grouped_rows(runs)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    for name,rows in (("method_variants",variants),("method_contexts",contexts),
                      ("method_retention",retention),("input_audit",audits)):
        write_csv(args.out_dir/(name+".csv"),rows)
    result=dict(generated_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),status="complete" if len(runs)==16 else "partial",
                expected_runs=16,completed_runs=len(runs),corpus_sha256=sha,
                manifest_sha256=digest(args.manifest),review_summary_sha256=digest(review_path),
                human_review_completed=False,input_audits=audits,runs=runs,
                methods_by_variant=variants,methods_context=contexts,methods_retention=retention)
    (args.out_dir/"comparison.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    write_paper_outputs(args.paper_dir,variants,contexts,retention,len(runs))
    if not args.skip_plot:
        plot_results(args.out_dir,variants)
    lines=[f"最终D评测：{len(runs)}/16份通过完整720输入、语料和预测哈希、逐条重新解析评分检查。",
           "仅包含最终manifest的base、SFT及IPC修复后RL模型；未完成重复不是0分。",
           "三种子取算术均值与样本标准差；base仅一次。不要将双顺序输入视为独立故事。",
           "主结果360对/720输入。排除32个歧义来源后264对/528输入；排除全部37个待复核来源后249对/498输入。",
           "情境双版本成功分母60（30组×2显示顺序）；双版本且双顺序成功分母30组。",
           "逐条意见来自AI审阅，真人复核仍待完成；沿用此前固定mask，不改标签。",""]
    for method in METHODS:
        rows=[r for r in variants if r["method"]==method and r["subset"]=="all"]
        lines.append(f"{LABELS[method]}: {rows[0]['n_repeats']}/{rows[0]['expected_repeats']}；原题/改写/干扰/情境V = "+
                     "/".join("待完成" if r["verif_strict_mean"] is None else f"{r['verif_strict_mean']:.2f}%" for r in rows))
    (args.out_dir/"report_zh.txt").write_text("\n".join(lines)+"\n")
    print(f"Final challenge: {len(runs)}/16 complete; {args.out_dir}")
    if args.require_complete and len(runs)!=16:
        raise SystemExit("Final challenge comparison is incomplete; inspect input_audit.csv")


if __name__=="__main__":
    main()
