"""Recompute all tables, figures, and statistics in the final paper from saved predictions.

This script requires no GPU and performs no model inference or API calls. It reads
the original TRIP dataset, the saved model predictions and LLM judge verdicts under
results/, independently re-parses and re-scores every prediction against the project
scorer, and writes all LaTeX tables and PDF figures into final_paper/.

Usage:
    python scripts/reproduce_paper.py
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics as st
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_challenge_closeout import audit_prediction_file  # noqa: E402
from analyze_clean_retention import (  # noqa: E402
    bootstrap_changes,
    compare_predictions,
    context_for,
    fixed_pair_state_comparison,
    mean_sd,
    rescore,
)
from analyze_degradation import LADDER, write_csv  # noqa: E402
from analyze_final_results import verify_rows  # noqa: E402
from eval_challenge import summarize  # noqa: E402
from trip_common import entity_match, extract_json, norm_value, score, split_thinking  # noqa: E402
from trip_data import ADJ  # noqa: E402
from weight_study_config import CONFIGS as WEIGHT_CONFIGS  # noqa: E402
import widen_tables  # noqa: E402

FROZEN = ROOT / "final_paper/frozen"
GENERATED = ROOT / "final_paper/generated"
METRICS = ("accuracy", "consistency", "verif_strict")

METHODS = ("base", "answer", "conflict", "tiered", "sft", "sft_answer", "sft_conflict", "sft_tiered")
LABELS = {
    "base": "Base (zero-shot)",
    "answer": "Base + Answer RL",
    "conflict": "Base + Answer + Conflict RL",
    "tiered": "Base + Full Explanation RL",
    "sft": "SFT",
    "sft_answer": "SFT + Answer RL",
    "sft_conflict": "SFT + Answer + Conflict RL",
    "sft_tiered": "SFT + Full Explanation RL",
    "fewshot": "Base (4-shot)",
    "larger": "Qwen3.5-9B (zero-shot)",
}
SHORT = {
    "base": "Base",
    "answer": "Base + A",
    "conflict": "Base + AC",
    "tiered": "Base + Full",
    "sft": "SFT",
    "sft_answer": "SFT + A",
    "sft_conflict": "SFT + AC",
    "sft_tiered": "SFT + Full",
    "fewshot": "Base (4-shot)",
    "larger": "Qwen3.5-9B",
}
CONT = ("sft_answer", "sft_conflict", "sft_tiered")
CONT_LABEL = {
    "sft_answer": "Answer RL",
    "sft_conflict": "Answer + Conflict RL",
    "sft_tiered": "Full Explanation RL",
}

MODEL_RUNS = (
    [("base", "base", 0)]
    + [("answer", f"ipc_check_answer_s{s}", s) for s in (1, 2, 3)]
    + [("conflict", f"ipc_check_conflict_s{s}", s) for s in (1, 2, 3)]
    + [("tiered", f"ipc_check_tiered_s{s}", s) for s in (1, 2, 3)]
    + [("sft", f"supp_sft_s{s}", s) for s in (1, 2, 3)]
    + [("sft_answer", f"supp_sft_answer_s{s}", s) for s in (1, 2, 3)]
    + [("sft_conflict", f"exp_sft_conflict_s{s}", s) for s in (1, 2, 3)]
    + [("sft_tiered", f"supp_sft_tiered_s{s}", s) for s in (1, 2, 3)]
)

WEIGHT_LABELS = {
    "default": "Default",
    "explain_low": "Half C/V bonuses",
    "explain_high": "Double C/V bonuses",
    "conflict_heavy": "More C reward",
    "state_heavy": "More V reward",
    "no_format": "No format bonus",
    "more_format": "Double format bonus",
}

FACTS = {}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def esc(value):
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


def cell(values, digits=1):
    vals = [100 * float(v) for v in values if v is not None]
    if not vals:
        return "--"
    if len(vals) > 1:
        return f"${st.mean(vals):.{digits}f} \\pm {st.stdev(vals):.{digits}f}$"
    return f"{vals[0]:.{digits}f}"


def write_frozen(name, lines):
    (FROZEN / name).write_text("\n".join(lines) + "\n")


def groups(records, method):
    seeds = (0,) if method == "base" else (1, 2, 3)
    return [records["test", method, s] for s in seeds]


def strict_state_pass(ex, obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("state"), dict):
        return 0
    try:
        pair = tuple(int(x) - 1 for x in obj["conflict"])
        g = ex["gold_states"][f"{pair[0]}-{pair[1]}"]
    except (KeyError, ValueError, TypeError, IndexError):
        return 0
    pred = obj["state"]
    att = str(pred.get("attribute", "")).strip().lower()
    for target in g["contra"] or g["nondefault"]:
        if target["attribute"] != att or not entity_match(pred.get("entity"), target["entity"]):
            continue
        if any(target[k] is None for k in ("after_i", "needed_by_j")):
            continue
        if att in ADJ:
            good = all(norm_value(att, pred.get(k)) == ADJ[att].index(target[k]) for k in ("after_i", "needed_by_j"))
        else:
            norm = lambda v: re.sub(r"\s+", " ", str(v).strip().casefold())
            good = all(norm(pred.get(k, "")) == norm(target[k]) for k in ("after_i", "needed_by_j"))
        if good:
            return 1
    return 0


def load_all_predictions():
    context = {s: context_for(s) for s in ("dev", "test")}
    records = {}
    for method, run, seed in MODEL_RUNS:
        spec = dict(run=run, method=method, seed=seed)
        for split, ctx in context.items():
            path = ROOT / f"results/final/evaluations/{run}_full_{split}.jsonl"
            summary = json.loads(path.with_suffix(".summary.json").read_text())
            assert summary["status"] == "complete" and summary["predictions_sha256"] == sha256(path), path
            rows = read_jsonl(path)
            _, indexed = rescore(rows, ctx)
            ds = verify_rows(rows, spec, split, ctx["examples"], list(ctx["items"].values()))
            by_id = {(r["example_id"], r["swap"]): r for r in ds}
            for key, row in indexed.items():
                obj = extract_json(split_thinking(row["raw"])[1])
                d = by_id[key]
                d["strict_values"] = int(d["consistency"] and strict_state_pass(ctx["examples"][key[0]], obj))
                d["pred"] = obj
                d["raw"] = row["raw"]
            records[split, method, seed] = by_id

    baselines = {}
    plan_path = ROOT / "experiments/paper_expansion_inference.json"
    plan = json.loads(plan_path.read_text())
    for variant in ("fewshot", "larger"):
        cfg = plan["baselines"][variant]
        for split in ("dev", "test"):
            path = ROOT / f"results/paper_expansion/baselines/{variant}_{split}.jsonl"
            summary = json.loads(path.with_suffix(".summary.json").read_text())
            assert summary["status"] == "complete" and summary["predictions_sha256"] == sha256(path)
            rows = read_jsonl(path)
            ctx = context[split]
            indexed = {}
            for r in rows:
                key = (r["example_id"], r["swap"])
                obj = extract_json(split_thinking(r["raw"])[1])
                scored = score(ctx["items"][key], ctx["examples"][key[0]], obj)
                assert all(r[k] == scored[k] for k in METRICS)
                assert r["n_tokens"] <= cfg["max_tokens"]
                r["strict_values"] = int(r["consistency"] and strict_state_pass(ctx["examples"][key[0]], obj))
                indexed[key] = r
            assert set(indexed) == set(ctx["items"])
            baselines[split, variant] = indexed

    return context, records, baselines


def build_main_table(records, baselines):
    lines = [r"\begin{tabular}{lrrrr}\toprule", r"Method & A & C & V & Avg. \\\midrule"]

    def add_row(label, gs):
        cells = []
        for metric in (*METRICS, "average"):
            vals = [
                st.mean(st.mean(r[k] for k in METRICS) if metric == "average" else r[metric] for r in g.values())
                for g in gs
            ]
            cells.append(cell(vals, 2))
            FACTS[f"{label}|{metric}"] = (
                100 * st.mean(vals),
                100 * st.stdev(vals) if len(vals) > 1 else None,
            )
        lines.append(label + " & " + " & ".join(cells) + r" \\")

    for m in METHODS:
        if m == "sft":
            lines.append(r"\midrule")
        add_row(LABELS[m], groups(records, m))
        if m == "base":
            for v in ("fewshot", "larger"):
                add_row(LABELS[v], [baselines["test", v]])
    lines.append(r"\bottomrule\end{tabular}")
    write_frozen("results_test.tex", lines)


def build_orders_errors_subsets(records):
    errors, subset = {}, []
    ls = [
        r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrr}\toprule",
        r"& & \multicolumn{2}{c}{Right in both orders} \\\cmidrule(lr){3-4}",
        r"Method & Answers A & $A$ & $V$ \\\midrule",
    ]
    for m in METHODS:
        rr = []
        for g in groups(records, m):
            pairs = defaultdict(list)
            for r in g.values():
                pairs[r["example_id"]].append(r)
            rr.append(
                dict(
                    choice_A=st.mean(r["predicted_choice"].strip().upper() == "A" for r in g.values()),
                    A_both=st.mean(all(r["accuracy"] for r in p) for p in pairs.values()),
                    V_both=st.mean(all(r["verif_strict"] for r in p) for p in pairs.values()),
                )
            )
            for e in (1, 0):
                sel = [r for r in g.values() if r["explicit_conflict"] == e]
                subset.append(dict(method=m, explicit=e, n=len(sel), V=st.mean(r["verif_strict"] for r in sel)))
        ls.append(SHORT[m] + " & " + " & ".join(cell([r[k] for r in rr]) for k in ("choice_A", "A_both", "V_both")) + r" \\")
        allrows = [r for g in groups(records, m) for r in g.values()]
        errors[m] = dict(n=len(allrows), **{k: sum(r["error_stage"] == k for r in allrows) for k in LADDER})
        assert sum(errors[m][k] for k in LADDER) == errors[m]["n"]

    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Test choice-letter frequency and success in both story orders (\%). "
        r"Right in both orders: share of the 351 story pairs answered ($A$) or explained ($V$) correctly in both story orders.}\label{tab:expanded-order}\end{table}",
    ]
    write_frozen("order.tex", ls)

    ls = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrr}\toprule",
        r"Method & Outputs & Parse & Answer & Conflict & State & Pass $V$ \\\midrule",
    ]
    for m in METHODS:
        ls.append(LABELS[m] + " & " + " & ".join(f"{errors[m][k]:,}" for k in ("n", *LADDER)) + r" \\")
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Test errors assigned to the first failed check. Each trained method pools three seeds ($3\times702$ outputs). "
        r"State errors occur after a correct choice and conflict pair; an earlier error can hide later failures.}\label{tab:expanded-errors}\end{table*}",
    ]
    write_frozen("errors.tex", ls)
    FACTS["errors"] = errors

    cats = ("missing_state", "wrong_attribute", "wrong_entity_for_attribute", "wrong_values")
    ls = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrr}\toprule",
        r"Method & State errors & Missing & Attribute & Entity & Values & Attribute (\%) \\\midrule",
    ]
    for m in METHODS:
        rows = [r for g in groups(records, m) for r in g.values()]
        c = Counter(r["state_error_given_correct_answer_conflict"] for r in rows)
        n = sum(c[k] for k in cats)
        assert n == errors[m]["wrong_state"]
        p = f'{100 * c["wrong_attribute"] / n:.1f}' if n else "--"
        ls.append(LABELS[m] + " & " + " & ".join(f"{x:,}" for x in (n, *(c[k] for k in cats))) + " & " + p + r" \\")
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Test state errors after a correct answer and conflict pair. Counts pool three seeds per trained method. "
        r"Categories assign the first failure in the order missing state, attribute, entity, then values; attribute percentages use State errors as their denominator.}\label{tab:error-test}\end{table*}",
    ]
    write_frozen("state_errors.tex", ls)
    FACTS["subset_rows"] = subset


def load_cached_verdicts():
    verdicts = {}
    for path in sorted((ROOT / "results/paper_expansion").glob("judge*_verdicts.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in verdicts:
                assert verdicts[row["id"]]["verdict"] == row["verdict"]
            verdicts[row["id"]] = row
    return verdicts


def build_subsets_and_judge(context, records, baselines):
    verdicts = load_cached_verdicts()
    subset = FACTS.pop("subset_rows")
    n_exp = {e: next(r["n"] for r in subset if r["explicit"] == e) for e in (1, 0)}

    ls = [
        r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrr}\toprule",
        r"& \multicolumn{2}{c}{$V$} & \multicolumn{2}{c}{Judge agrees} \\\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & Full & Partial & Full & Partial \\\midrule",
    ]
    for m in METHODS:
        if m == "answer":
            continue
        vals = [[r["V"] for r in subset if r["method"] == m and r["explicit"] == e] for e in (1, 0)]
        judged = []
        for e in (1, 0):
            acc = passed = 0
            for g in groups(records, m):
                for r in g.values():
                    if not r["verif_strict"] or r["explicit_conflict"] != e:
                        continue
                    ex = context["test"]["examples"][r["example_id"]]
                    o = (0, 1) if r["swap"] == 0 else (1, 0)
                    d = dict(story_A=ex["stories"][o[0]], story_B=ex["stories"][o[1]], candidate=r["pred"])
                    k = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
                    acc += 1
                    passed += int(verdicts[k]["semantic_pass"])
            judged.append((acc, passed))
        jc = [f"{100 * p / a:.1f}" if a else "--" for a, p in judged]
        ls.append(SHORT[m] + " & " + " & ".join(cell(v) for v in vals) + " & " + " & ".join(jc) + r" \\")
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Test results on fully annotated (Full, "
        f"{n_exp[1]} inputs) and partially annotated stories (Partial, {n_exp[0]} inputs). $V$: full-explanation accuracy (\\%, seed mean $\\pm$ SD). "
        r"Judge agrees: share of the outputs that pass $V$ which the LLM judge also accepts (\%, pooled over seeds). Base + Answer RL has no $V$ passes and is omitted.}\label{tab:expanded-subsets}\end{table}",
    ]
    write_frozen("subsets.tex", ls)

    order = ("base", "fewshot", "larger", "answer", "conflict", "tiered", "sft", "sft_answer", "sft_conflict", "sft_tiered")
    ls = [
        r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrr}\toprule",
        r"Method & Pass $V$ & Judge agrees & Both agree \\\midrule",
    ]
    total = passed = 0
    for m in order:
        gs = [baselines["test", m]] if m in ("fewshot", "larger") else groups(records, m)
        run_stats = []
        for g in gs:
            acc_g = pass_g = 0
            for r in g.values():
                if not r["verif_strict"]:
                    continue
                ex = context["test"]["examples"][r["example_id"]]
                o = (0, 1) if r["swap"] == 0 else (1, 0)
                d = dict(story_A=ex["stories"][o[0]], story_B=ex["stories"][o[1]], candidate=r["pred"])
                k = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
                acc_g += 1
                pass_g += int(verdicts[k]["semantic_pass"])
            run_stats.append(
                dict(
                    accepted=acc_g,
                    semantic_pass=pass_g,
                    precision=(pass_g / acc_g) if acc_g else None,
                    verified_yield=pass_g / len(g),
                )
            )
        acc = sum(r["accepted"] for r in run_stats)
        total += acc
        passed += sum(r["semantic_pass"] for r in run_stats)
        prec = [r["precision"] for r in run_stats if r["precision"] is not None]
        ls.append(
            SHORT[m]
            + f" & {acc:,} & "
            + (cell(prec) if prec else "--")
            + " & "
            + cell([r["verified_yield"] for r in run_stats])
            + r" \\"
        )
        if m == "larger":
            ls.append(r"\midrule")
        FACTS[f"judge|{m}"] = (
            100 * st.mean(prec) if prec else None,
            100 * st.mean(r["verified_yield"] for r in run_stats),
        )
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{LLM review of all Test outputs that pass $V$ (counts pool seeds). Judge agrees: share of these outputs the judge also accepts. Both agree: share of all inputs that pass both $V$ and the judge. "
        r"Rates are seed means $\pm$ SD (\%); Judge agrees averages only seeds with at least one output that passes $V$.}\label{tab:semantic-review}\end{table}",
    ]
    write_frozen("judge.tex", ls)
    FACTS["judge_total"] = (total, total - passed)


def build_plots(context, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    examples = context["test"]["examples"]
    gold_attrs = {
        k: set(g["attribute"] for pair in ex["gold_states"].values() for g in (pair["contra"] or pair["nondefault"]))
        for k, ex in examples.items()
    }
    gold = Counter()
    for attrs in gold_attrs.values():
        for a in attrs:
            gold[a] += 1 / len(attrs)
    top = [a for a, _ in gold.most_common(6)]
    if "h_wet" not in top:
        top.append("h_wet")
    cats = top + ["Other", "Missing/invalid"]

    def bucket(a):
        if a in top:
            return a
        return "Other" if a in set(ADJ) | {"location", "h_location"} else "Missing/invalid"

    dist = {}
    for m in ("gold", *METHODS):
        cnt = Counter()
        if m == "gold":
            for a, n in gold.items():
                cnt[bucket(a)] += n
        else:
            for g in groups(records, m):
                for r in g.values():
                    cnt[bucket(r["predicted_attribute"])] += 1
        total = sum(cnt.values())
        dist[m] = {c: cnt[c] / total for c in cats}
    FACTS["h_wet"] = {m: 100 * dist[m]["h_wet"] for m in dist}

    fig, ax = plt.subplots(figsize=(5, 3.0))
    left = np.zeros(len(METHODS) + 1)
    colors = list(plt.get_cmap("tab10").colors)
    for j, a in enumerate(cats):
        vals = [100 * dist[m][a] for m in ("gold", *METHODS)]
        ax.barh(np.arange(len(vals)), vals, left=left, label=a, color=colors[j % 10])
        left += vals
    ax.set_yticks(range(len(METHODS) + 1), ["Gold", *[SHORT[m] for m in METHODS]])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Attribute distribution (%)")
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.17), frameon=False)
    fig.tight_layout()
    fig.savefig(FROZEN / "attribute_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    slices = [(a, {e for e, s in gold_attrs.items() if a in s}) for a, _ in gold.most_common(6)]
    for lo, hi, name in ((1, 1, "Gap 1"), (2, 2, "Gap 2"), (3, 100, "Gap 3+")):
        slices.append((name, {e for e, ex in examples.items() if lo <= min(j - i for i, j in ex["confl_pairs"]) <= hi}))
    mat = []
    for name, ids in slices:
        row = []
        for m in METHODS:
            vals = [st.mean(r["verif_strict"] for r in g.values() if r["example_id"] in ids) for g in groups(records, m)]
            row.append(100 * st.mean(vals))
            FACTS[f"sub|{m}|{name}"] = 100 * st.mean(vals)
        mat.append(row)
    fig, ax = plt.subplots(figsize=(5.2, 3))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(slices)), [f"{n} (n={len(i)})" for n, i in slices])
    ax.set_xticks(range(len(METHODS)), [SHORT[m] for m in METHODS], rotation=35, ha="right")
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else "black")
    fig.colorbar(im, ax=ax, label="Full-explanation accuracy V (%)", fraction=0.04, pad=0.03)
    fig.tight_layout()
    fig.savefig(FROZEN / "subgroup_v.pdf", bbox_inches="tight")
    plt.close(fig)


def build_curves(context):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traj_path = ROOT / "results/paper_expansion/training_trajectories.csv"
    if (ROOT / "outputs/ipc_check_answer_s1/val").is_dir() and (ROOT / "outputs/exp_sft_conflict_s1/val").is_dir():
        rows = []
        rl_runs = [x for x in MODEL_RUNS if x[0] not in ("base", "sft")]
        for m, run, seed in rl_runs:
            spec = dict(run=run, method=m, seed=seed)
            for p in sorted((ROOT / "outputs" / run / "val").glob("*.jsonl"), key=lambda p: int(p.stem)):
                raw = read_jsonl(p)
                if len(raw) != 644:
                    continue
                ds = verify_rows(raw, spec, "dev", context["dev"]["examples"], list(context["dev"]["items"].values()))
                rows.append(
                    dict(
                        run=run,
                        method=m,
                        seed=seed,
                        step=int(p.stem),
                        **{k: st.mean(r[k] for r in ds) for k in METRICS},
                        choice_A=st.mean(r["predicted_choice"].strip().upper() == "A" for r in ds),
                    )
                )
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(traj_path, rows)
    else:
        rows = [
            dict(
                run=r["run"],
                method=r["method"],
                seed=int(r["seed"]),
                step=int(r["step"]),
                accuracy=float(r["accuracy"]),
                consistency=float(r["consistency"]),
                verif_strict=float(r["verif_strict"]),
                choice_A=float(r["choice_A"]),
            )
            for r in csv.DictReader(traj_path.open())
        ]

    fig, axs = plt.subplots(1, 3, figsize=(10, 2.65), sharex=True, sharey=True)
    colors = ["#2764c4", "#cb7c28", "#168473", "#8847aa"]
    keys = [*METRICS, "choice_A"]
    labels = ["A", "C", "V", "Choose A"]
    for ax, method in zip(axs, ("answer", "conflict", "tiered")):
        for metric, color, label in zip(keys, colors, labels):
            rr = [r for r in rows if r["method"] == method]
            style = "--" if metric == "choice_A" else "-"
            for seed in (1, 2, 3):
                ss = sorted((r for r in rr if r["seed"] == seed), key=lambda r: r["step"])
                ax.plot([r["step"] for r in ss], [100 * r[metric] for r in ss], color=color, alpha=0.35, lw=0.75, ls=style)
            common = sorted(k for k in {r["step"] for r in rr} if sum(r["step"] == k for r in rr) == 3)
            means = np.array([100 * st.mean(r[metric] for r in rr if r["step"] == k) for k in common])
            sd = np.array([100 * st.stdev(r[metric] for r in rr if r["step"] == k) for k in common])
            ax.plot(common, means, color=color, ls=style, lw=1.8, label=label)
            ax.fill_between(common, means - sd, means + sd, color=color, alpha=0.08)
        ax.set_title(SHORT[method])
        ax.set_xlabel("GRPO updates")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.15)
    axs[0].set_ylabel("Dev accuracy (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(GENERATED / "direct_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for m, color in (("sft_answer", "#2764c4"), ("sft_conflict", "#cb7c28"), ("sft_tiered", "#168473")):
        rr = [r for r in rows if r["method"] == m]
        for seed in (1, 2, 3):
            ss = sorted((r for r in rr if r["seed"] == seed), key=lambda r: r["step"])
            ax.plot([r["step"] for r in ss], [100 * r["verif_strict"] for r in ss], color=color, alpha=0.35, lw=0.8)
        common = sorted(k for k in {r["step"] for r in rr} if sum(r["step"] == k for r in rr) == 3)
        means = np.array([100 * st.mean(r["verif_strict"] for r in rr if r["step"] == k) for k in common])
        sd = np.array([100 * st.stdev(r["verif_strict"] for r in rr if r["step"] == k) for k in common])
        ax.plot(common, means, color=color, lw=2, label=LABELS[m])
        ax.fill_between(common, means - sd, means + sd, color=color, alpha=0.1)
        FACTS[f"curve|{m}"] = dict(zip(common, means.round(1).tolist()))
    ax.set_xlabel("GRPO updates")
    ax.set_ylabel("Dev V (%)")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FROZEN / "sft_continuation_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def build_comparisons_and_per_seed(records):
    comp = {}
    pairs_to_compare = (
        ("sft", "sft_answer"),
        ("sft", "sft_conflict"),
        ("sft", "sft_tiered"),
        ("sft_answer", "sft_tiered"),
        ("sft_conflict", "sft_tiered"),
    )
    for base, m in pairs_to_compare:
        rows, effects = [], []
        for seed in (1, 2, 3):
            before, after = records["test", base, seed], records["test", m, seed]
            changes, _, diff = compare_predictions(before, after)
            changes.update(fixed_pair_state_comparison(before, after))
            rows.append(dict(seed=seed, **changes))
            effects.append(diff)
        comp[base, m] = dict(
            per_seed=rows,
            delta_pp={k: mean_sd([r[k + "_delta_pp"] for r in rows]) for k in METRICS},
            paired_story_bootstrap_95pct=bootstrap_changes(effects, samples=2000),
        )

    ls = [
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrr}\toprule",
        r"Reward after SFT & Seed & Lost & Gained & Still correct (\%) \\\midrule",
    ]
    for m in CONT:
        c = comp["sft", m]
        for r in c["per_seed"]:
            ls.append(
                CONT_LABEL[m].removesuffix(" RL")
                + f' & {r["seed"]} & {r["verif_strict_lost"]} & {r["verif_strict_gained"]} & {100 * r["verif_strict_retained_given_correct"]:.1f}'
                + r" \\"
            )
        FACTS[f"trans|{m}"] = dict(
            R=100 * st.mean(r["verif_strict_retained_given_correct"] for r in c["per_seed"]),
            lost=[r["verif_strict_lost"] for r in c["per_seed"]],
            gained=[r["verif_strict_gained"] for r in c["per_seed"]],
            fixed=(
                sum(r["same_correct_pair_n"] for r in c["per_seed"]),
                sum(r["same_correct_pair_V_before"] for r in c["per_seed"]),
                sum(r["same_correct_pair_V_after"] for r in c["per_seed"]),
            ),
            delta={k: c["delta_pp"][k]["mean"] for k in METRICS},
        )
        if m != CONT[-1]:
            ls.append(r"\midrule")
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Input-by-input comparison with the SFT checkpoint each run starts from (Test, 702 inputs per seed). "
        r"Lost: inputs SFT explains correctly ($V=1$) but the RL model does not; Gained: the reverse. Still correct: share of the correct explanations of SFT that remain correct after RL.}\label{tab:main-transitions}\end{table}",
    ]
    write_frozen("transitions.tex", ls)

    ls = [
        r"\begin{table*}[t]\centering\small",
        r"\begin{tabular}{lrrr}\toprule",
        r"Comparison & $\Delta A$ [95\% CI] & $\Delta C$ [95\% CI] & $\Delta V$ [95\% CI] \\\midrule",
    ]
    for base, m in pairs_to_compare:
        c = comp[base, m]
        name = CONT_LABEL[m] + r" $-$ " + ("SFT" if base == "sft" else CONT_LABEL[base])
        cells = [
            f'{c["delta_pp"][k]["mean"]:+.2f} [{c["paired_story_bootstrap_95pct"][k]["low_pp"]:+.2f}, {c["paired_story_bootstrap_95pct"][k]["high_pp"]:+.2f}]'
            for k in METRICS
        ]
        ls.append(name + " & " + " & ".join(cells) + r" \\")
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Paired Test contrasts between the RL runs after SFT, in percentage points. Differences average the three same-seed comparisons; "
        r"95\% intervals use 2,000 bootstrap resamples of story pairs, keeping both story orders of a pair together.}\label{tab:rerun-contrasts}\end{table*}",
    ]
    write_frozen("contrasts.tex", ls)

    ls = [
        r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrrr}\toprule",
        r"Method & Seed & A & C & V & Avg. \\\midrule",
    ]
    for m in ("sft", *CONT):
        for s in (1, 2, 3):
            g = records["test", m, s]
            v = [100 * st.mean(r[k] for r in g.values()) for k in METRICS]
            ls.append(SHORT[m] + f" & {s} & " + " & ".join(f"{x:.2f}" for x in (*v, st.mean(v))) + r" \\")
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Per-seed Test results of SFT and the three RL runs after it (\%, 702 inputs per run). Each RL run with seed $s$ starts from SFT seed $s$. A and AC abbreviate Answer RL and Answer + Conflict RL.}\label{tab:rerun-seeds}\end{table}",
    ]
    write_frozen("per_seed.tex", ls)


def build_qualitative(context, records):
    ls = [
        r"\begin{table*}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcclc}\toprule",
        r"Method & Choice & Pair & Entity / attribute: after $\rightarrow$ required & $V$ \\\midrule",
    ]
    excerpts = []
    for number, eid in enumerate(("257-C0", "752-C1"), 1):
        ex = context["test"]["examples"][eid]
        i, j = ex["confl_pairs"][0]
        imp = 1 - ex["label"]
        story = ex["stories"][imp]
        excerpts.append(f'Example {number}, implausible story {"AB"[imp]}: ({i + 1}) {story[i]} ({j + 1}) {story[j]}')
        ls.append(r"\multicolumn{5}{l}{\emph{Example " + str(number) + r"} (gold choice " + "AB"[ex["label"]] + r")} \\")
        for m in METHODS:
            row = records["test", m, 0 if m == "base" else 1][eid, 0]
            obj = row["pred"] or {}
            state = obj.get("state", {}) if isinstance(obj.get("state"), dict) else {}
            phrase = (
                esc(state.get("entity", ""))
                + " / "
                + esc(state.get("attribute", ""))
                + ": "
                + esc(state.get("after_i", ""))
                + r" $\rightarrow$ "
                + esc(state.get("needed_by_j", ""))
            )
            pair = ",".join(str(v) for v in obj.get("conflict", []))
            ls.append(LABELS[m] + " & " + esc(obj.get("plausible", "")) + " & " + pair + " & " + phrase + f' & {row["verif_strict"]}' + r" \\")
        ls.append(r"\midrule")
    ls[-1] = r"\bottomrule\end{tabular}"
    ls += [
        r"\caption{Test outputs for two examples (original story order; seed 1 for trained methods). "
        + esc(" ".join(excerpts))
        + r" Models received both full stories; the excerpts show the annotated conflict.}\label{tab:qualitative}\end{table*}"
    ]
    write_frozen("qualitative.tex", ls)


def build_challenge():
    corpus_path = ROOT / "data/challenge/challenge_v1.jsonl"
    corpus = read_jsonl(corpus_path)
    corpus_sha = sha256(corpus_path)
    review_path = ROOT / "results/challenge_review/review_summary.json"
    if not review_path.exists():
        review_path = ROOT / "results/formal/closeout_d/review_summary.json"
    review = json.loads(review_path.read_text())

    runs = {
        "base": [("base", 0)],
        "answer": [(f"ipc_check_answer_s{s}", s) for s in (1, 2, 3)],
        "conflict": [(f"ipc_check_conflict_s{s}", s) for s in (1, 2, 3)],
        "tiered": [(f"ipc_check_tiered_s{s}", s) for s in (1, 2, 3)],
        "sft": [(f"supp_sft_s{s}", s) for s in (1, 2, 3)],
        "sft_answer": [(f"supp_sft_answer_s{s}", s) for s in (1, 2, 3)],
        "sft_conflict": [(f"exp_sft_conflict_s{s}", s) for s in (1, 2, 3)],
        "sft_tiered": [(f"supp_sft_tiered_s{s}", s) for s in (1, 2, 3)],
    }
    data, sens = [], []
    for m, rr in runs.items():
        for run, seed in rr:
            folder = "results/paper_expansion/challenge" if m.startswith("sft") else "results/final/challenge_eval"
            path = ROOT / folder / f"{run}_challenge.jsonl"
            recorded = json.loads(path.with_suffix(".summary.json").read_text()).get("model")
            rows, _ = audit_prediction_file(path, dict(name=run, model=recorded), corpus_sha, corpus)
            s = summarize(rows)
            pairs = defaultdict(list)
            for row in rows:
                if row["variant"] == "context_contrast":
                    pairs[row["group_id"], row["swap"]].append(row)
            both = sum(all(x["verif_strict"] for x in v) for v in pairs.values())
            succ = sum(x["verif_strict"] for v in pairs.values() for x in v)
            data.append(
                dict(
                    method=m,
                    seed=seed,
                    all_A=st.mean(x["accuracy"] for x in rows),
                    original=s["by_variant"]["original"]["verif_strict"],
                    paraphrase=s["paired_perturbations"]["paraphrase"]["verif_strict"]["retained_given_original_correct"],
                    distractor=s["paired_perturbations"]["distractor"]["verif_strict"]["retained_given_original_correct"],
                    continuation=2 * both / succ if succ else None,
                )
            )
            for subset in ("all", "exclude_label_ambiguity", "exclude_all_review_flags"):
                excl = set(review["sensitivity_masks"][subset])
                for variant in ("original", "paraphrase", "distractor"):
                    sel = [x for x in rows if x["example_id"] not in excl and x["variant"] == variant]
                    sens.append(
                        dict(
                            method=m,
                            subset=subset,
                            variant=variant,
                            n=len(sel),
                            V=st.mean(x["verif_strict"] for x in sel),
                        )
                    )

    ls = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrr}\toprule",
        r"& & & \multicolumn{3}{c}{Correct explanation stays correct after} \\\cmidrule(lr){4-6}",
        r"Method & All $A$ & Original $V$ & Paraphrase & Inserted sentence & New ending \\\midrule",
    ]
    for m in METHODS:
        rr = [r for r in data if r["method"] == m]
        ls.append(
            LABELS[m]
            + " & "
            + " & ".join(cell([r[k] for r in rr]) for k in ("all_A", "original", "paraphrase", "distractor", "continuation"))
            + r" \\"
        )
        FACTS[f"chal|{m}"] = {
            k: (100 * st.mean(v) if (v := [r[k] for r in rr if r[k] is not None]) else None)
            for k in ("all_A", "original", "paraphrase", "distractor", "continuation")
        }
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Results on the edited stories (\%, seed mean $\pm$ SD). All $A$ covers 720 inputs; original $V$ uses 200. "
        r"The last three columns take the inputs whose explanation passes $V$ and report the share whose edited version also passes $V$: a paraphrase or an inserted irrelevant sentence (same answer), "
        r"or the other ending of the pair (answer reversed, so the explanation must change). Seeds without any correct explanation are left out of the mean; -- marks a method with none.}\label{tab:expanded-challenge}\end{table*}",
    ]
    write_frozen("challenge.tex", ls)

    ls = [
        r"\begin{table*}[t]\centering\small\begin{tabular}{llrrr}\toprule",
        r"Method & Subset & Original $V$ & Paraphrase $V$ & Inserted sentence $V$ \\\midrule",
    ]
    subsets_meta = (
        ("all", "All"),
        ("exclude_label_ambiguity", "Without 32 ambiguous originals"),
        ("exclude_all_review_flags", "Without all 37 flagged originals"),
    )
    for m in METHODS:
        for subset, label in subsets_meta:
            rr = [r for r in sens if r["method"] == m and r["subset"] == subset]
            ls.append(
                SHORT[m]
                + " & "
                + label
                + " & "
                + " & ".join(cell([r["V"] for r in rr if r["variant"] == v]) for v in ("original", "paraphrase", "distractor"))
                + r" \\"
            )
            FACTS[f"sens|{m}|{subset}"] = 100 * st.mean(r["V"] for r in rr if r["variant"] == "original")
    ls += [
        r"\bottomrule\end{tabular}",
        r"\caption{Sensitivity to LLM-flagged original pairs. Values are percentages (seed mean $\pm$ SD). "
        r"Each column has 200, 136, and 126 inputs in the three subsets. Changed-ending pairs are kept.}\label{tab:challenge-sensitivity}\end{table*}",
    ]
    write_frozen("challenge_sensitivity.tex", ls)


def build_weight_sensitivity():
    signal = json.loads((ROOT / "results/reward_weights/signal_audit.json").read_text())
    blocks = [
        r"\paragraph{Coefficient variations.}",
        r"We compare the default with six alternatives that vary explanation strength, redistribute the conflict/state bonuses, or change the format bonus (Table~\ref{tab:weight-grid}).",
        r"\begin{table}[ht]\centering\small\setlength{\tabcolsep}{3pt}\begin{tabular}{lrrrr}\toprule",
        r"Condition & $w_A$ & $w_F$ & $w_C$ & $w_V$ \\\midrule",
    ]
    for name, w in WEIGHT_CONFIGS.items():
        blocks.append(WEIGHT_LABELS[name] + " & " + " & ".join(f"{x:g}" for x in w) + r" \\")
    blocks.append(
        r"\bottomrule\end{tabular}\caption{Coefficient settings for reweighting the same saved responses. Changing explanation strength and reallocating a fixed explanation bonus probe different effects.}\label{tab:weight-grid}\end{table}"
    )
    blocks.append(r"\paragraph{Reweighting saved responses.}")
    blocks.append(
        f'We rescore the {signal["outputs"]:,} responses sampled during the first 50 updates of two SFT + Full Explanation RL runs (seeds 1 and 2), '
        f'and reweight the same {signal["groups"]:,} prompt groups of eight responses under every setting. '
        "We use two seeds and 50 updates to keep this auxiliary analysis small while retaining thousands of response groups. "
        "The seeds are the first two by numerical ID, and the window is a contiguous prefix containing every response from those updates, so neither is chosen by reward or evaluation score. "
        f'The format indicator is constant within {100 * signal["constant_format_groups"] / signal["groups"]:.2f}\\% of groups. '
        "A constant format bonus cancels when GRPO centers rewards within a group. "
        "For groups with two reward levels, positive changes preserving the levels give the same normalized advantage direction; multi-level groups can change. "
        f'Only {signal["configurations"][0]["informative_groups"]:,}/{signal["groups"]:,} groups have nonzero default advantages. '
        r"Table~\ref{tab:weight-signals} measures changes in the fixed sampled responses."
    )
    blocks.append(r"\begin{table}[ht]\centering\small\setlength{\tabcolsep}{3pt}\begin{tabular}{lrrr}\toprule")
    blocks.append(r"Condition & Reversals & Same (\%) & Cosine \\\midrule")
    for r in signal["configurations"]:
        blocks.append(
            f'{WEIGHT_LABELS[r["config"]]} & {r["strict_pair_rank_reversals"]} & {100 * r["unchanged_direction_rate"]:.2f} & {r["mean_advantage_cosine"]:.4f}'
            + r" \\"
        )
    blocks.append(
        r"\bottomrule\end{tabular}\caption{Reward sensitivity on saved responses. Same denotes the percentage of unchanged advantage directions; Cosine is their mean cosine similarity. Direction statistics use groups with a nonzero default advantage; a newly zero advantage is counted as changed, with cosine zero. Strict reversals count response pairs whose ordering flips.}\label{tab:weight-signals}\end{table}"
    )
    alts = [r for r in signal["configurations"] if r["config"] != "default"]
    low = min(r["mean_advantage_cosine"] for r in alts)
    high = max(r["mean_advantage_cosine"] for r in alts)
    blocks.append(
        f"Across the tested coefficient changes, no strict reward-order reversal occurs, and mean advantage-direction cosine similarity ranges from {low:.4f} to {high:.4f}."
    )
    (FROZEN / "weight_sensitivity.tex").write_text("\n\n".join(blocks) + "\n")


def build_story_prose():
    ch = {m: FACTS[f"chal|{m}"] for m in METHODS}
    sft = ("sft", *CONT)

    def rng(key, ms=sft):
        v = [ch[m][key] for m in ms]
        return f"{min(v):.0f}--{max(v):.0f}\\%"

    def f(m, k):
        return f"{ch[m][k]:.1f}\\%"

    parts = [f'{f(m, "continuation")} after {CONT_LABEL[m]}' for m in CONT]
    cont_after = ", ".join(parts[:-1]) + ", and " + parts[-1]
    max_gap = max(abs(ch[m]["original"] - ch["sft"]["original"]) for m in CONT) + 0.05

    body = (
        "A correct explanation usually stays correct when the answer stays the same, but rarely carries over to a new ending. "
        f'For the four SFT models, {rng("paraphrase")} of correct explanations stay correct after a paraphrase and {rng("distractor")} after an inserted irrelevant sentence. '
        f'When the ending changes and the answer flips, the other ending is also explained correctly in only {rng("continuation")} of cases (Table~\\ref{{tab:expanded-challenge}}). '
        f'Base + Full Explanation RL shows the same gap: {f("tiered", "paraphrase")} and {f("tiered", "distractor")} against {f("tiered", "continuation")}. '
        f'RL after SFT lowers the new-ending figure from {f("sft", "continuation")} to {cont_after}, '
        f"while $V$ on the original stories stays within {max_gap:.0f} points of SFT.\n"
    )
    (FROZEN / "story_change_body.tex").write_text(body)
    (FROZEN / "intro_story_change.tex").write_text(
        "Explanations that are stable under small edits can still fail to adapt. "
        f'For the four SFT models, {rng("paraphrase")} of correct explanations stay correct after a paraphrase, '
        f'but only {rng("continuation")} carry over to a new ending that reverses the answer.\n'
    )
    (FROZEN / "discussion_story_change.tex").write_text(
        "Correct explanations mostly stay correct after paraphrases and inserted sentences, yet rarely carry over to a new ending. "
        "This pattern suggests that the model attaches an explanation to a familiar story more than it derives one from what the ending requires. "
        "An evaluation that only rewords the input would miss this.\n"
    )

    s = {m: (FACTS[f"sens|{m}|all"], FACTS[f"sens|{m}|exclude_all_review_flags"]) for m in ("tiered", *sft)}
    keep = [m for m in sft if m != "sft_tiered"]
    (FROZEN / "validity_flagged.tex").write_text(
        "An LLM review flagged 37 of the 100 original pairs behind the edited stories as having an ambiguous label or annotation (Appendix~\\ref{app:challenge}). "
        "Removing them with their edited versions raises $V$ on the original stories of "
        + ", ".join(f"{LABELS[m]} from {s[m][0]:.1f}\\% to {s[m][1]:.1f}\\%" for m in keep[:-1])
        + f", and {LABELS[keep[-1]]} from {s[keep[-1]][0]:.1f}\\% to {s[keep[-1]][1]:.1f}\\%"
        + f', but SFT + Full Explanation RL only from {s["sft_tiered"][0]:.1f}\\% to {s["sft_tiered"][1]:.1f}\\%. '
        "Its correct explanations rely more on pairs whose annotations the review questions.\n"
    )

    (FROZEN / "abstract.tex").write_text(
        "Does rewarding a correct answer also produce a correct explanation? We study this on TRIP, where a model must choose the plausible story, "
        "locate conflicting sentences in the other story, and identify the incompatible physical state. "
        "We train Qwen3.5-2B with GRPO under answer, answer-plus-conflict, and full-explanation rewards, starting from the base model or from supervised explanation training (SFT), with three seeds each. "
        "From the base model, Answer RL raises Test choice accuracy from 50.1\\% to 86.1\\% but drives full-explanation accuracy to zero; "
        "only the full reward raises it, to 21.7\\%, with lower choice accuracy (68.4\\%). "
        "After SFT, Answer RL and Answer + Conflict RL lower full-explanation accuracy from the SFT level of 50.1\\% to 47.5\\% and 48.0\\%, "
        "while Full Explanation RL keeps it at 50.3\\% and has the highest mean $(A+C+V)/3$ among the four SFT methods (71.87\\% on Test). "
        f'For the four SFT models, {rng("paraphrase")} of correct explanations stay correct after a paraphrase, '
        f'but only {rng("continuation")} carry over to a new ending that reverses the answer.\n'
    )
    (FROZEN / "conclusion.tex").write_text(
        "Rewarding a correct answer does not by itself produce a correct explanation. From the base model, Answer RL raises choice accuracy to 86.1\\% "
        "while full-explanation accuracy falls to zero, and only a reward on the full explanation raises it (to 21.7\\%), with lower and less stable choice accuracy. "
        "After SFT, rewards that leave the state unscored lower full-explanation accuracy, while Full Explanation RL keeps it at the SFT level (50.3\\% versus 50.1\\%) "
        "and has the highest Avg. on Test (71.87\\%). "
        "Correct explanations stay correct under paraphrases and inserted sentences but rarely carry over to a new ending that reverses the answer. "
        "Explanations therefore need their own training signal and their own evaluation: answer accuracy stands in for neither.\n"
    )


def main():
    FROZEN.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)
    context, records, baselines = load_all_predictions()
    build_main_table(records, baselines)
    build_orders_errors_subsets(records)
    build_subsets_and_judge(context, records, baselines)
    build_plots(context, records)
    build_curves(context)
    build_comparisons_and_per_seed(records)
    build_qualitative(context, records)
    build_challenge()
    build_weight_sensitivity()
    build_story_prose()
    widen_tables.main()
    summary = {
        "status": "ok",
        "methods_verified": len(METHODS) + 2,
        "test_results": {
            LABELS[m]: round(FACTS[f"{LABELS[m]}|verif_strict"][0], 2) for m in ("base", "answer", "conflict", "tiered", "sft", "sft_answer", "sft_conflict", "sft_tiered")
        },
        "judge_reviewed_test_outputs": FACTS["judge_total"][0],
        "judge_rejected_test_outputs": FACTS["judge_total"][1],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
