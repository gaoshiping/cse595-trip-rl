#!/usr/bin/env python3
"""Analyze selected saved TRIP dev runs; no training, test access, or audit edits.

Example: python scripts/analyze_closeout_a.py --runs 'ipc_check_*'
Outputs use the frozen project scorer, with supplemental selected-pair diagnostics.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from analyze_degradation import (aggregate, bootstrap_final, diagnose, dump_json,
                                 fingerprint, sha256, write_completion, write_csv)
from trip_common import build_items, extract_json, normalize_rf, split_thinking
from trip_data import load

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ('all', 'explicit_conflict', 'fallback')


def selected_pair_source(run, output, ex):
    """A story with an explicit pair can also contain another fallback pair."""
    pred = extract_json(split_thinking(output)[1])
    if run.startswith('grpo_rf_'):
        pred = normalize_rf(pred)
    try:
        pair = tuple(int(pred['conflict'][k]) - 1 for k in (0, 1))
    except (TypeError, ValueError, KeyError, IndexError):
        return 'invalid_pair'
    gold = ex['gold_states'].get(f'{pair[0]}-{pair[1]}')
    if gold is None:
        return 'non_gold_pair'
    return 'explicit' if gold['contra'] else 'fallback'


def discover_runs(root, patterns):
    found = []
    for pattern in patterns:
        matches = sorted(p for p in (root / 'outputs').glob(pattern)
                         if p.is_dir() and (p / 'val').is_dir())
        if not matches:
            raise ValueError(f'No saved validation outputs match {pattern!r} in outputs/. '
                             'Use --runs with your run directory name or a quoted glob.')
        for path in matches:
            if path.name not in found:
                found.append(path.name)
    return found


def extended_aggregate(rows, subset):
    result = aggregate(rows, subset)
    value_templates = collections.Counter()
    for row in rows:
        if row['state_template'] == '<missing>':
            signature = '<missing>'
        else:
            state = json.loads(row['state_template'])
            signature = json.dumps({k: state.get(k) for k in ('attribute', 'after_i', 'needed_by_j')},
                                   ensure_ascii=False, sort_keys=True)
        value_templates[signature] += 1
    signature, count = value_templates.most_common(1)[0]
    result['state_values_without_entity_top1'] = signature
    result['state_values_without_entity_top1_count'] = count
    result['state_values_without_entity_top1_share'] = count / len(rows)
    for source in ('explicit', 'fallback'):
        n = sum(r['verif_strict'] and r['selected_pair_source'] == source for r in rows)
        result[f'verified_selected_{source}_count'] = n
        result[f'verified_selected_{source}_rate'] = n / len(rows)
    assert (result['verified_selected_explicit_count'] +
            result['verified_selected_fallback_count'] == sum(r['verif_strict'] for r in rows))
    return result


def make_plots(out, summaries, runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    ncols = min(3, len(runs)); nrows = (len(runs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows), squeeze=False,
                             sharex=True, sharey=True)
    for ax, run in zip(axes.flat, runs):
        rr = [r for r in summaries if r['run'] == run and r['subset'] == 'all']
        for metric, label, color in [('accuracy', 'A: correct choice', '#2861d7'),
                                     ('consistency', 'C: choice + conflict', '#d98231'),
                                     ('verif_strict', 'V: project state check', '#078575')]:
            ax.plot([r['step'] for r in rr], [100 * r[metric] for r in rr],
                    label=label, color=color, lw=2)
        labels = {'ipc_check_answer_s1': 'Answer reward',
                  'ipc_check_conflict_s1': 'Answer + conflict reward',
                  'ipc_check_tiered_s1': 'Full explanation reward'}
        ax.set_title(labels.get(run, run.replace('ipc_check_', '')))
        ax.set_ylim(-2, 102)
        ax.set_xlabel('Training step'); ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(runs):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('Dev inputs (%)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, .07, 1, 1))
    for suffix in ('png', 'pdf'):
        fig.savefig(out / f'learning_curves.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def make_cases(out, records, byid, runs, max_steps):
    """Deterministic illustrative selection; these cases are not random samples."""
    index = {(r['run'], r['step'], r['example_id'], r['swap']): r for r in records}
    chosen = []; seen = set()
    for run in runs:
        start = min(r['step'] for r in records if r['run'] == run)
        final = max_steps[run]
        candidates = sorted((r for r in records if r['run'] == run and r['step'] == start),
                            key=lambda r: (r['example_id'], r['swap']))
        for change in ('V_lost_A_retained', 'V_gained'):
            for before in candidates:
                key = (before['example_id'], before['swap'])
                family = key[0].split('-C', 1)[0]
                after = index.get((run, final, *key))
                if family in seen or not after:
                    continue
                b, a = before['diag'], after['diag']
                qualifies = (b['verif_strict'] == 1 and a['verif_strict'] == 0 and a['accuracy'] == 1
                             and b['selected_pair_source'] == 'explicit'
                             if change == 'V_lost_A_retained' else b['verif_strict'] == 0 and a['verif_strict'] == 1
                             and a['selected_pair_source'] == 'explicit')
                if qualifies:
                    seen.add(family)
                    ex = byid[key[0]]
                    chosen.append({'example_id': key[0], 'swap': key[1], 'selected_for_run': run,
                                   'selection_rule': change,
                                   'story_A': ex['stories'][key[1]],
                                   'story_B': ex['stories'][1-key[1]],
                                   'gold_plausible': 'A' if ex['label'] == key[1] else 'B',
                                   'gold_conflict_pairs_1based': [[i+1, j+1] for i, j in ex['confl_pairs']],
                                   'gold_states': ex['gold_states'],
                                   'outputs': [r for r in records if (r['example_id'], r['swap']) == key
                                               and r['step'] in (0, 100, max_steps[r['run']])]})
                    break
    chosen = chosen[:5]
    dump_json(out / 'before_after_cases.json', {'selection': 'Deterministic illustrative cases: first lexicographic example per observed transition with an explicit selected pair at the V-passing checkpoint, up to five; no repeated story families (ID prefix before -C). Not a representative sample or causal proof.', 'cases': chosen})
    lines = ['真实同题前后输出（按确定规则选取的例子，不代表随机样本）', '']
    for case in chosen:
        lines += [f"题号 {case['example_id']} / swap={case['swap']}；选例原因 {case['selected_for_run']} {case['selection_rule']}",
                  f"正确选项 {case['gold_plausible']}；冲突句对 {case['gold_conflict_pairs_1based']}"]
        for label in ('A', 'B'):
            lines += [f'Story {label}:'] + [f'{i+1}. {s}' for i, s in enumerate(case[f'story_{label}'])]
        for r in case['outputs']:
            d = r['diag']; lines += [f"{r['run']} step {r['step']}: A/C/V={d['accuracy']}/{d['consistency']}/{d['verif_strict']}", r['output']]
        lines.append('')
    (out / 'before_after_cases.txt').write_text('\n'.join(lines) + '\n')


def analyze(root, out, patterns):
    runs = discover_runs(root, patterns)
    dev = load('dev'); byid = {d['example_id']: d for d in dev}
    lookup = {fingerprint(item['prompt']): item for item in build_items(dev)}
    assert len(dev) == 322 and len(lookup) == 644
    out.mkdir(parents=True, exist_ok=True)
    all_diags = []; summaries = []; records = []; manifest = []; skipped = []; latest = {}
    for run in runs:
        paths = sorted((root / 'outputs' / run / 'val').glob('*.jsonl'), key=lambda p: int(p.stem))
        completed = 0
        for path in paths:
            try:
                rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
            except json.JSONDecodeError:
                skipped.append({'path': str(path.relative_to(root)), 'reason': 'incomplete JSONL'}); continue
            if len(rows) != 644:
                skipped.append({'path': str(path.relative_to(root)), 'reason': f'{len(rows)} rows, expected 644'}); continue
            step = int(path.stem); ds = []; seen = set()
            for row in rows:
                item = lookup[fingerprint(row['input'])]; key = (item['example_id'], item['swap'])
                assert key not in seen, (path, key)
                seen.add(key); ex = byid[item['example_id']]
                d = diagnose(run, step, row, item, ex)
                d['selected_pair_source'] = selected_pair_source(run, row['output'], ex)
                ds.append(d)
                records.append(dict(run=run, step=step, example_id=item['example_id'], swap=item['swap'], output=row['output'], diag=d))
            for subset in SUBSETS:
                rr = ds if subset == 'all' else [r for r in ds if bool(r['explicit_conflict']) == (subset == 'explicit_conflict')]
                summaries.append(extended_aggregate(rr, subset))
            all_diags.extend(ds); latest[run] = step; completed += 1
            manifest.append({'path': str(path.relative_to(root)), 'sha256': sha256(path), 'n_rows': len(rows)})
        if not completed:
            raise ValueError(f'{run} has no complete 644-input dev checkpoint; check outputs/{run}/val/.')
    rng = np.random.default_rng(595); finals = []; wide = []
    for r in summaries:
        if r['step'] == latest[r['run']]:
            ds = [d for d in all_diags if d['run'] == r['run'] and d['step'] == r['step']
                  and (r['subset'] == 'all' or bool(d['explicit_conflict']) == (r['subset'] == 'explicit_conflict'))]
            finals.append(dict(r, **bootstrap_final(ds, rng)))
    for run in runs:
        row = dict(run=run, step=latest[run])
        for r in (r for r in finals if r['run'] == run):
            prefix = r['subset']
            for key in ('n_inputs', 'n_story_pairs', 'accuracy', 'consistency', 'verif_strict',
                        'count_fully_correct', 'verified_selected_explicit_count', 'verified_selected_fallback_count'):
                row[f'{prefix}_{key}'] = r[key]
        wide.append(row)
    write_csv(out / 'learning_curves.csv', summaries)
    write_csv(out / 'final_summary.csv', finals)
    write_csv(out / 'final_by_subset.csv', wide)
    write_csv(out / 'per_output_diagnostics.csv.gz', all_diags)
    dump_json(out / 'provenance.json', {'input_files': manifest, 'requested_patterns': patterns, 'run_ids': runs,
        'max_steps': latest, 'outputs_recomputed': len(all_diags), 'skipped_incomplete_files': skipped,
        'scorer_sha256': sha256(root / 'scripts/trip_common.py'), 'data_loader_sha256': sha256(root / 'scripts/trip_data.py'),
        'analysis_script_sha256': sha256(Path(__file__)), 'test_evaluated': False,
        'subset_definition': 'explicit_conflict: at least one annotated pair has contra states; another selected pair may still use fallback. fallback: no annotated pair has contra states.',
        'V_definition': 'Joint answer, gold conflict pair and project strict state check; not independently verified semantic correctness.',
        'sampling_note': 'Each story appears twice with swapped A/B. Confidence intervals resample story pairs, not independent inputs. Selected runs are reported separately; do not pool with historical IPC runs.'})
    make_plots(out, summaries, runs); make_cases(out, records, byid, runs, latest)
    lines = ['A 动态分析：保存输出的可复算结果',
             'A=选项正确；C=选项和冲突句对均正确；V=前两项正确且通过项目状态匹配。V不是独立语义审核通过率。',
             '每个检查点322对故事×两个顺序=644输入；显式矛盾子集214对/428输入，fallback子集108对/216输入。',
             '显式子集指至少有一组显式状态；多句对故事中另一组仍可能走fallback。附表单列所选句对的状态来源。', '']
    for run in runs:
        rr = [r for r in summaries if r['run'] == run and r['subset'] == 'all']
        a, b = rr[0], rr[-1]
        lines.append(f"{run}: step {a['step']}→{b['step']}; A {100*a['accuracy']:.2f}→{100*b['accuracy']:.2f}%, C {100*a['consistency']:.2f}→{100*b['consistency']:.2f}%, V {100*a['verif_strict']:.2f}→{100*b['verif_strict']:.2f}%")
        for r in (r for r in finals if r['run'] == run):
            lines.append(f"  {r['subset']}: V {r['count_fully_correct']}/{r['n_inputs']}={100*r['verif_strict']:.2f}%; 其中所选句对显式 {r['verified_selected_explicit_count']}，所选句对fallback {r['verified_selected_fallback_count']}")
        lines.append(f"  最终解释整体模板最高频 {b['explanation_template_top1_share']:.2%}；状态模板最高频 {b['state_template_top1_share']:.2%}；越界索引 {b['out_of_bounds_indices']:.2%}；空冲突 {b['empty_conflict']:.2%}")
        lines.append(f"  忽略实体名后，属性与双值的最高频模板 {b['state_values_without_entity_top1']}：{b['state_values_without_entity_top1_count']}/{b['n_inputs']}。这不等于完整状态JSON或整个解释相同。")
    lines += ['', '这些clean结果为独立隔离IPC后的seed1复跑；不能据此宣称修复后多seed稳定，也不能与旧三seed合并。',
              '观察到训练过程中的输出变化不等于单凭案例证明因果；奖励方法间比较应结合固定配置及独立复跑范围。',
              '格式通过只代表字段/类型齐全，不保证句号范围、实体属性或语义正确。',
              'before_after_cases为明确规则挑选的真实例子；所有汇总由完整644输入计算。原人工审阅表未被改写。']
    (out / 'results_report_zh.txt').write_text('\n'.join(lines) + '\n')
    write_completion(out, summaries, len(all_diags), len(manifest))
    return {'runs': runs, 'outputs': len(all_diags), 'checkpoints': len(manifest), 'out': str(out)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', default=['ipc_check_*'], help='Run names or quoted globs under outputs/; only selected runs are required.')
    p.add_argument('--out', type=Path, default=ROOT / 'results/formal/closeout_a/current')
    args = p.parse_args()
    try:
        result = analyze(ROOT, args.out, args.runs)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
