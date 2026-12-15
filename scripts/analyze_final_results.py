#!/usr/bin/env python3
"""CPU-only final TRIP analysis for a base model plus 15 trained models.

python scripts/analyze_final_results.py --splits dev --allow-incomplete
python scripts/analyze_final_results.py --splits dev test

No inference is performed. Test predictions must already exist in the final
evaluation directory; the script never substitutes development data for test.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
from pathlib import Path
import statistics

import numpy as np

from analyze_closeout_a import extended_aggregate, selected_pair_source
from analyze_degradation import diagnose, dump_json, fingerprint, sha256, write_csv
from trip_common import build_items, extract_json, split_thinking, well_formed
from trip_data import load

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('accuracy', 'consistency', 'verif_strict')
SUBSETS = ('all', 'explicit_conflict', 'fallback')
METHODS = ('base', 'answer', 'conflict', 'tiered', 'sft', 'sft_answer')
AB_METHODS = ('answer', 'conflict', 'tiered')
LABELS = {'base': 'Base model', 'answer': 'Answer reward', 'conflict': 'Answer + conflict', 'tiered': 'Full explanation',
          'sft': 'Supervised explanations', 'sft_answer': 'SFT + answer reward'}
EXPECTED_PAIRS = {'dev': 322, 'test': 351}
ERROR_STAGE_COUNTS = ('count_parse_fail', 'count_wrong_answer', 'count_wrong_conflict',
                      'count_wrong_state', 'count_fully_correct')
STATE_ERROR_COUNTS = ('count_state_missing_state_given_C', 'count_state_wrong_attribute_given_C',
                      'count_state_wrong_entity_for_attribute_given_C', 'count_state_wrong_values_given_C')


def registry():
    return [{'run': 'base', 'method': 'base', 'seed': 0}] + [{'run': f"{'formal' if method == 'sft' else 'ipc_check'}_{method}_s{seed}",
             'method': method, 'seed': seed}
            for method in METHODS if method != 'base' for seed in (1, 2, 3)]


def choose_source(root, evaluations, entry, split):
    final = evaluations / f"{entry['run']}_full_{split}.jsonl"
    summary = final.with_suffix('.summary.json')
    if final.exists():
        if not summary.exists():
            return None, 'final predictions present but completion summary missing'
        return final, 'independent_final_evaluation'
    if split == 'test' or entry['method'] == 'base':
        return None, f'final {split} predictions not available'
    if entry['method'] == 'sft':
        prior = root / 'results/formal/sft' / f"{entry['run']}_full_dev.jsonl"
        if prior.exists() and prior.with_suffix('.summary.json').exists():
            return prior, 'existing_full_dev_sft_evaluation'
    else:
        prior = root / 'outputs' / entry['run'] / 'val/200.jsonl'
        marker = prior.parents[1] / 'formal_completed.json'
        if prior.exists() and marker.exists():
            return prior, 'fixed_step200_training_validation'
    return None, 'completed development predictions not available'


def verify_rows(rows, entry, split, examples, items):
    expected = {(item['example_id'], item['swap']): item for item in items}
    by_prompt = {fingerprint(item['prompt']): item for item in items}
    found = {}; diagnostics = []
    for row in rows:
        if 'input' in row:
            item = by_prompt[fingerprint(row['input'])]
            text = row['output']
        else:
            item = expected[(row['example_id'], row['swap'])]
            text = row['raw']
        key = item['example_id'], item['swap']
        if key in found:
            raise ValueError(f"Duplicate identity in {entry['run']} {split}: {key}")
        for field in ('gts', 'gold_letter'):
            if field in row and row[field] != item['gold_letter']:
                raise ValueError(f'Incorrect saved gold label: {key}')
        parsed = extract_json(split_thinking(text)[1])
        for metric in METRICS:
            if row[metric] not in (0, 1):
                raise ValueError(f'Saved {metric} is not binary: {key}')
        if 'pred' in row and row['pred'] != parsed:
            raise ValueError(f'Saved parsed prediction differs from raw output: {key}')
        # Preserve stored scores for diagnose()'s exact cross-check; only F may
        # be absent in the older standalone evaluator's output schema.
        scored_row = dict(row, output=text, gts=item['gold_letter'])
        scored_row.setdefault('format_ok', int(well_formed(parsed)))
        ex = examples[item['example_id']]
        step = 0 if entry['method'] == 'base' else (162 if entry['method'] == 'sft' else 200)
        d = diagnose(entry['run'], step,
                     scored_row, item, ex)
        d.update(method=entry['method'], seed=entry['seed'], split=split,
                 selected_pair_source=selected_pair_source(entry['run'], text, ex))
        found[key] = d; diagnostics.append(d)
    if set(found) != set(expected):
        raise ValueError(f"Incomplete identities for {entry['run']} {split}: {len(found)}/{len(expected)}")
    return diagnostics


def subset_rows(rows, subset):
    return rows if subset == 'all' else [r for r in rows
        if bool(r['explicit_conflict']) == (subset == 'explicit_conflict')]


def pair_matrix(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['example_id']].append(row)
    keys = sorted(grouped)
    if not all(len(grouped[key]) == 2 and {r['swap'] for r in grouped[key]} == {0, 1} for key in keys):
        raise ValueError('Each bootstrap cluster must contain exactly both A/B orders.')
    return keys, np.array([[statistics.mean(r[m] for r in grouped[key]) for m in METRICS]
                          for key in keys], dtype=float)


def cluster_ci(matrix, rng, n_resamples):
    if len(matrix) == 0:
        raise ValueError('Cannot bootstrap an empty subset')
    draws = rng.integers(0, len(matrix), (n_resamples, len(matrix)))
    bounds = np.quantile(matrix[draws].mean(axis=1), [.025, .975], axis=0)
    return {f'{metric}_ci_{side}': float(bounds[i, j]) for j, metric in enumerate(METRICS)
            for i, side in enumerate(('low', 'high'))}


def summarize_run(rows, entry, split, subset, rng, n_resamples):
    selected = subset_rows(rows, subset)
    summary = extended_aggregate(selected, subset)
    _, matrix = pair_matrix(selected)
    return {**summary, **entry, 'split': split, **cluster_ci(matrix, rng, n_resamples)}


def summarize_methods(per_run):
    result = []
    for split in sorted({r['split'] for r in per_run}):
        for method in METHODS:
            for subset in SUBSETS:
                rr = [r for r in per_run if (r['split'], r['method'], r['subset']) == (split, method, subset)]
                if not rr:
                    continue
                expected = 1 if method == 'base' else 3
                row = dict(split=split, method=method, subset=subset, n_seeds=len(rr),
                           seeds=','.join(str(r['seed']) for r in rr), complete_three_seeds=method != 'base' and len(rr) == 3,
                           expected_runs=expected, complete_expected_runs=len(rr) == expected,
                           n_inputs_per_seed=rr[0]['n_inputs'], n_story_pairs=rr[0]['n_story_pairs'])
                for key in (*METRICS, 'format_ok', 'verified_selected_explicit_rate',
                            'verified_selected_fallback_rate', 'both_orders_correct_accuracy',
                            'both_orders_correct_verif'):
                    values = [r[key] for r in rr]
                    row[key + '_mean'] = statistics.mean(values)
                    row[key + '_sd'] = statistics.stdev(values) if len(values) > 1 else None
                result.append(row)
    return result


def order_diagnostics(rows, entry, split):
    """Count successes on both orders, using story identity rather than row order."""
    pairs, matrix = pair_matrix(rows)
    return dict(**entry, split=split, n_inputs=len(rows), n_story_pairs=len(pairs),
                count_choice_A=sum(r['predicted_choice'] == 'A' for r in rows),
                count_choice_B=sum(r['predicted_choice'] == 'B' for r in rows),
                count_choice_other=sum(r['predicted_choice'] not in ('A', 'B') for r in rows),
                count_both_orders_A=int((matrix[:, 0] == 1).sum()),
                count_both_orders_V=int((matrix[:, 2] == 1).sum()))


def order_table(methods, split):
    rows = {r['method']: r for r in methods if r['split'] == split and r['subset'] == 'all'}
    if len(rows) != len(METHODS) or any(not r['complete_expected_runs'] for r in rows.values()):
        return r'\emph{Order comparison awaits complete model coverage.}' + '\n'
    labels = {**LABELS, 'sft': 'SFT', 'sft_answer': 'SFT + answer'}
    lines = [r'\begin{table}[t]', r'\centering\small', r'\begin{tabular}{lrr}', r'\toprule',
             r'Method & $A_{\text{both}}$ & $V_{\text{both}}$\\', r'\midrule']
    for method in METHODS:
        row = rows[method]; cells = []
        for metric in ('both_orders_correct_accuracy', 'both_orders_correct_verif'):
            mean, sd = row[metric + '_mean'], row[metric + '_sd']
            cells.append(f'${100*mean:.1f} \\pm {100*sd:.1f}$' if sd is not None else f'{100*mean:.1f}')
        lines.append(labels[method] + ' & ' + ' & '.join(cells) + r' \\')
    n = rows['base']['n_story_pairs']
    lines += [r'\bottomrule\end{tabular}',
              r'\caption{Success on both presentation orders (\%), over ' + str(n) +
              f' {split} story pairs per seed. Trained methods report mean $\\pm$ sample SD. '
              r'$A_{\text{both}}$ requires the correct story in both orders; $V_{\text{both}}$ additionally '
              r'requires accepted conflict and state predictions in both.}\label{tab:order-' + split + '}',
              r'\end{table}']
    return '\n'.join(lines) + '\n'


def paired_comparisons(by_run, entries, splits, rng, n_resamples):
    output = []; lookup = {(e['method'], e['seed']): e['run'] for e in entries}
    for split in splits:
        for first, second in [('answer', 'conflict'), ('answer', 'tiered'),
                              ('conflict', 'tiered'), ('sft', 'sft_answer')]:
            for subset in SUBSETS:
                differences = []; seeds = []; identities = None
                for seed in (1, 2, 3):
                    a = by_run.get((lookup[first, seed], split)); b = by_run.get((lookup[second, seed], split))
                    if a is None or b is None:
                        continue
                    ids_a, ma = pair_matrix(subset_rows(a, subset)); ids_b, mb = pair_matrix(subset_rows(b, subset))
                    if ids_a != ids_b or (identities is not None and ids_a != identities):
                        raise ValueError('Comparison identities differ across methods or seeds')
                    identities = ids_a; differences.append(mb - ma); seeds.append(seed)
                if not differences:
                    continue
                matrix = np.mean(differences, axis=0)
                row = dict(split=split, subset=subset, baseline=first, comparison=second,
                           difference='comparison minus baseline', n_seeds=len(seeds),
                           seeds=','.join(map(str, seeds)), n_story_pairs=len(identities),
                           bootstrap_unit='story pair; both orders and all available seeds remain together')
                for j, metric in enumerate(METRICS):
                    means = [float(m[:, j].mean()) for m in differences]
                    row[metric + '_delta'] = statistics.mean(means)
                    row[metric + '_seed_sd'] = statistics.stdev(means) if len(means) > 1 else None
                row.update(cluster_ci(matrix, rng, n_resamples)); output.append(row)
    return output


def percent(mean, sd):
    return f'${100*mean:.2f} \\pm {100*sd:.2f}$' if sd is not None else f'{100*mean:.2f}'


def summarize_errors(per_run):
    """Pool counts, not conditional percentages, over the complete input set.

Each ordered story is counted once per seed. State labels are the first
failed check among missing state, attribute, entity, and value, conditional
on the answer and selected conflict pair already being correct.
"""
    runs = []; seen = set()
    count_keys = ERROR_STAGE_COUNTS + STATE_ERROR_COUNTS
    for row in per_run:
        if row['subset'] != 'all':
            continue
        key = row['split'], row['run']
        if key in seen:
            raise ValueError(f'Duplicate error-count run: {key}')
        seen.add(key)
        counts = {k: int(row[k]) for k in count_keys}
        n = int(row['n_inputs'])
        if n <= 0 or n != row['n_inputs'] or any(counts[k] != row[k] or counts[k] < 0 for k in count_keys):
            raise ValueError(f'Invalid error counts: {key}')
        if sum(counts[k] for k in ERROR_STAGE_COUNTS) != n:
            raise ValueError(f'Error stages do not partition all inputs: {key}')
        if sum(counts[k] for k in STATE_ERROR_COUNTS) != counts['count_wrong_state']:
            raise ValueError(f'State categories do not partition state failures: {key}')
        if (row['count_state_matched_given_C'] != counts['count_fully_correct'] or
                row['conditional_state_denominator'] != counts['count_wrong_state'] + counts['count_fully_correct']):
            raise ValueError(f'Conditional C denominator or matched-state count differs: {key}')
        record = {k: row[k] for k in ('split', 'run', 'method', 'seed')}
        record.update(n_inputs=n, **counts)
        denom = counts['count_wrong_state']
        record['attribute_share_of_state_failures_pct'] = (
            100 * counts['count_state_wrong_attribute_given_C'] / denom if denom else None)
        runs.append(record)
    methods = []
    for split in sorted({r['split'] for r in runs}):
        for method in METHODS:
            selected = [r for r in runs if (r['split'], r['method']) == (split, method)]
            if not selected:
                continue
            if len({r['seed'] for r in selected}) != len(selected):
                raise ValueError(f'Duplicate error-count seed: {split} {method}')
            pooled = {k: sum(r[k] for r in selected) for k in ('n_inputs', *count_keys)}
            denom = pooled['count_wrong_state']
            methods.append(dict(split=split, method=method, n_seeds=len(selected),
                                expected_runs=1 if method == 'base' else 3,
                                count_unit='ordered input x seed; not independent stories',
                                attribute_share_of_state_failures_pct=(
                                    100 * pooled['count_state_wrong_attribute_given_C'] / denom if denom else None),
                                **pooled))
    return runs, methods


def write_error_tables(out, per_run, splits):
    runs, methods = summarize_errors(per_run)
    write_csv(out / 'error_breakdown_per_run.csv', runs)
    write_csv(out / 'error_breakdown_by_method.csv', methods)
    for split in splits:
        rows = [r for r in methods if r['split'] == split]
        table_path = out / f'error_breakdown_{split}.tex'
        text_path = out / f'error_findings_{split}.tex'
        if len(rows) != len(METHODS) or any(r['n_seeds'] != r['expected_runs'] for r in rows):
            table_path.write_text(r'\emph{Error breakdown awaits complete model coverage.}' + '\n')
            text_path.write_text('')
            continue
        label = 'Held-out test' if split == 'test' else 'Development'
        table = [r'\begin{table*}[t]', r'\centering\small',
                 r'\begin{tabular}{lrrrrrr}', r'\toprule',
                 r'\multicolumn{7}{l}{(a) First failed stage, or complete check passed}\\',
                 r'Method & $N$ & Parse & Answer & Conflict & State & Pass $V$\\', r'\midrule']
        for r in rows:
            table.append(' & '.join([LABELS[r['method']], str(r['n_inputs'])] +
                                   [str(r[k]) for k in ERROR_STAGE_COUNTS]) + r' \\')
        table += [r'\bottomrule\end{tabular}', r'\par\medskip',
                  r'\begin{tabular}{lrrrrrr}', r'\toprule',
                  r'\multicolumn{7}{l}{(b) State failures only ($C=1$, $V=0$)}\\',
                  r'Method & State errors & Missing & Attribute & Entity & Values & Attribute (\%)\\', r'\midrule']
        for r in rows:
            share = r['attribute_share_of_state_failures_pct']
            table.append(' & '.join([LABELS[r['method']], str(r['count_wrong_state'])] +
                                   [str(r[k]) for k in STATE_ERROR_COUNTS] +
                                   [f'{share:.1f}' if share is not None else '--']) + r' \\')
        table += [r'\bottomrule\end{tabular}',
                  r'\caption{' + label + r' error counts from independently evaluated final checkpoints. '
                  r'Trained methods pool three seeds; the initial model is evaluated once. '
                  r'$N$ counts ordered inputs across seeds, not distinct stories. Panel (a) partitions '
                  r'all $N$ outputs. Panel (b) partitions only State errors; its percentage denominator '
                  r'is that column, not all inputs or all $C$ successes. Categories use the first '
                  r'failed check in the order missing state, attribute, entity, then values.}'
                  + r'\label{tab:error-' + split + '}', r'\end{table*}']
        table_path.write_text('\n'.join(table) + '\n')
        trained = [r for r in rows if r['method'] != 'base']
        shares = [r['attribute_share_of_state_failures_pct'] for r in trained]
        answer1 = next(r for r in runs if r['split'] == split and r['method'] == 'answer' and r['seed'] == 1)
        by_method = {r['method']: r for r in rows}
        a, c, full, sft, after = (by_method[m] for m in ('answer', 'conflict', 'tiered', 'sft', 'sft_answer'))
        if any(share is None for share in shares) or answer1['attribute_share_of_state_failures_pct'] is None:
            text_path.write_text('A state-error proportion is undefined when its state-failure denominator is zero.\n')
            continue
        passage = (f"On the {split} split, attribute mismatches account for {min(shares):.1f}--{max(shares):.1f}\\% "
                   "of state failures across trained methods. For answer-reward seed 1, "
                   f"{answer1['count_state_wrong_attribute_given_C']} of {answer1['count_wrong_state']} state failures "
                   f"({answer1['attribute_share_of_state_failures_pct']:.1f}\\%) are attribute mismatches. "
                   "Pooling seeds, the corresponding proportions are "
                   f"{a['attribute_share_of_state_failures_pct']:.1f}\\% for answer reward, "
                   f"{c['attribute_share_of_state_failures_pct']:.1f}\\% for conflict reward, and "
                   f"{full['attribute_share_of_state_failures_pct']:.1f}\\% for full reward. "
                   "Attribute errors remain the largest category after SFT "
                   f"({sft['attribute_share_of_state_failures_pct']:.1f}\\%) and its RL continuation "
                   f"({after['attribute_share_of_state_failures_pct']:.1f}\\%), although entity and value errors "
                   "make up a larger share there.\n\n"
                   "The stage counts show a separate bottleneck: conflict failures account for "
                   f"{a['count_wrong_conflict']}/{a['n_inputs']} answer-reward outputs, whereas conflict reward "
                   f"leaves {c['count_wrong_state']}/{c['n_inputs']} outputs failing at the state stage. "
                   f"Full reward reduces the latter fraction to {full['count_wrong_state']}/{full['n_inputs']}, "
                   "but part of that change reflects more outputs failing earlier at the answer stage "
                   f"({full['count_wrong_answer']} versus {c['count_wrong_answer']}). "
                   "A lower unconditional state-error count alone therefore does not establish better state reasoning.\n")
        text_path.write_text(passage)


def latex_tables(out, methods, splits):
    for split in splits:
        (out / f'order_results_{split}.tex').write_text(order_table(methods, split))
        rows = [r for r in methods if r['split'] == split and r['subset'] == 'all']
        lines = [r'\begin{tabular}{lrrrr}', r'\toprule', r'Method & Runs & A & C & V \\', r'\midrule']
        for method in METHODS:
            row = next((r for r in rows if r['method'] == method), None)
            cells = [percent(row[m+'_mean'], row[m+'_sd']) for m in METRICS] if row else ['--'] * 3
            expected = 1 if method == 'base' else 3
            n = f"{row['n_seeds']}/{expected}" if row else f'0/{expected}'
            lines.append(f"{LABELS[method]} & {n} & " + ' & '.join(cells) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}']
        (out / f'final_results_{split}.tex').write_text('\n'.join(lines) + '\n')
        lines = [r'\begin{tabular}{lrr}', r'\toprule', r'Method & Explicit V & Fallback V \\', r'\midrule']
        for method in METHODS:
            cells = []
            for subset in SUBSETS[1:]:
                row = next((r for r in methods if (r['split'], r['method'], r['subset']) == (split, method, subset)), None)
                cells.append(percent(row['verif_strict_mean'], row['verif_strict_sd']) if row else '--')
            lines.append(LABELS[method] + ' & ' + ' & '.join(cells) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}']
        (out / f'final_subsets_{split}.tex').write_text('\n'.join(lines) + '\n')
        ab = {r['method']: r for r in rows if r['method'] in AB_METHODS}
        if len(ab) == 3 and all(r['n_seeds'] == 3 for r in ab.values()):
            a, c, v = (ab[m] for m in AB_METHODS)
            split_label = 'Development set' if split == 'dev' else 'Held-out test set'
            text = (f"\\paragraph{{{split_label}.}} Across three seeds, answer reward achieves {100*a['accuracy_mean']:.2f}\\% A and "
                    f"{100*a['verif_strict_mean']:.2f}\\% V. Adding conflict supervision yields "
                    f"{100*c['consistency_mean']:.2f}\\% C and {100*c['verif_strict_mean']:.2f}\\% V. "
                    f"The full explanation reward achieves {100*v['accuracy_mean']:.2f}\\% A, "
                    f"{100*v['consistency_mean']:.2f}\\% C, and {100*v['verif_strict_mean']:.2f}\\% V. "
                    f"Relative to answer reward, its mean changes are "
                    f"{100*(v['accuracy_mean']-a['accuracy_mean']):+.2f} percentage points in A and "
                    f"{100*(v['verif_strict_mean']-a['verif_strict_mean']):+.2f} points in V.")
        else:
            counts = ', '.join(f"{LABELS[m]} {ab[m]['n_seeds'] if m in ab else 0}/3" for m in AB_METHODS)
            text = (r'\emph{Three-seed comparison pending: ' + counts +
                    '. The table reports only available runs; missing runs are not imputed.}')
        (out / f'ab_results_{split}_text.tex').write_text(text + '\n')


def learning_curves(root, entries, examples, items):
    summaries = []; sources = []
    for entry in entries:
        if entry['method'] in ('base', 'sft'):
            continue
        for path in sorted((root / 'outputs' / entry['run'] / 'val').glob('*.jsonl'), key=lambda p: int(p.stem)):
            try:
                rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
            except json.JSONDecodeError:
                continue
            if len(rows) != len(items):
                continue
            ds = verify_rows(rows, entry, 'dev', examples, items)
            sources.append({'path': str(path.relative_to(root)), 'sha256': sha256(path), 'n_inputs': len(ds)})
            for d in ds:
                d['step'] = int(path.stem)
            for subset in SUBSETS:
                summary = extended_aggregate(subset_rows(ds, subset), subset)
                summaries.append({**summary, **entry, 'split': 'dev'})
    return summaries, sources


def plot_ab(out, curves):
    if not curves:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True, sharey=True)
    colors = ('#2861d7', '#d98231', '#078575')
    for ax, method in zip(axes, AB_METHODS):
        rows = [r for r in curves if r['method'] == method and r['subset'] == 'all']
        for metric, color, label in zip(METRICS, colors, ('A: choice', 'C: choice + conflict', 'V: project state check')):
            for seed in sorted({r['seed'] for r in rows}):
                rr = [r for r in rows if r['seed'] == seed]
                ax.plot([r['step'] for r in rr], [100*r[metric] for r in rr], color=color, alpha=.65, lw=1)
            full = [(step, [r[metric] for r in rows if r['step'] == step]) for step in sorted({r['step'] for r in rows})]
            full = [(step, vals) for step, vals in full if len(vals) == 3]
            if full:
                xs = [t for t, _ in full]; means = np.array([100*statistics.mean(v) for _, v in full])
                sds = np.array([100*statistics.stdev(v) for _, v in full])
                ax.plot(xs, means, color=color, lw=2, label=label)
                ax.fill_between(xs, means-sds, means+sds, color=color, alpha=.1)
            else:
                ax.plot([], [], color=color, label=label)
        ax.set_title(LABELS[method]); ax.set_xlabel('Training step'); ax.set_ylim(-2, 102); ax.grid(alpha=.2)
    axes[0].set_ylabel('Development inputs (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, .08, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'ab_learning_curves.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def run_analysis(root, out, evaluations, splits, allow_incomplete, n_resamples, include_curves=True):
    entries = registry(); coverage = []; by_run = {}; per_run = []; sources = []
    rng = np.random.default_rng(595); data = {}; all_diags = []
    for split in splits:
        available = [(entry, *choose_source(root, evaluations, entry, split)) for entry in entries]
        for entry, path, source_kind in available:
            coverage.append({**entry, 'split': split, 'available': path is not None, 'source_kind': source_kind,
                             'path': str(path.relative_to(root)) if path is not None and path.is_relative_to(root) else (str(path) if path else '')})
        if not any(path is not None for _, path, _ in available):
            # In particular, do not inspect test annotations before any test
            # predictions exist merely to fill a table's subset denominator.
            continue
        examples = load(split); items = build_items(examples); byid = {e['example_id']: e for e in examples}
        if len(examples) != EXPECTED_PAIRS[split]:
            raise ValueError(f'Unexpected {split} size: {len(examples)} pairs')
        data[split] = (byid, items)
        for entry, path, source_kind in available:
            if path is None:
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            ds = verify_rows(rows, entry, split, byid, items)
            summary_path = path.with_suffix('.summary.json')
            if summary_path.exists():
                summary = json.loads(summary_path.read_text())
                if summary['n'] != len(ds) or summary['split'] != split or summary['mode'] != 'full' or summary['thinking']:
                    raise ValueError(f'Evaluation settings or counts mismatch: {summary_path}')
                for metric in METRICS:
                    if abs(summary[metric] - statistics.mean(d[metric] for d in ds)) > 1e-10:
                        raise ValueError(f'Summary metric mismatch: {summary_path} {metric}')
            by_run[entry['run'], split] = ds; all_diags.extend(ds)
            for subset in SUBSETS:
                per_run.append(summarize_run(ds, entry, split, subset, rng, n_resamples))
            sources.append({'run': entry['run'], 'split': split, 'source_kind': source_kind,
                            'path': str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                            'sha256': sha256(path), 'n_inputs': len(ds), 'rescoring_mismatches': 0})
    missing = [r for r in coverage if not r['available']]
    if missing and not allow_incomplete:
        raise ValueError(f'{len(missing)} of {len(coverage)} model/split evaluations missing. '
                         'Use --allow-incomplete only for a clearly labeled progress snapshot. '
                         + ', '.join(f"{r['run']}:{r['split']}" for r in missing))
    methods = summarize_methods(per_run)
    for row in methods:
        matrices = []; identities = None
        for entry in entries:
            ds = by_run.get((entry['run'], row['split']))
            if entry['method'] != row['method'] or ds is None:
                continue
            ids, matrix = pair_matrix(subset_rows(ds, row['subset']))
            if identities is not None and ids != identities:
                raise ValueError('Method mean identities differ across seeds')
            identities = ids; matrices.append(matrix)
        row.update(cluster_ci(np.mean(matrices, axis=0), rng, n_resamples))
    comparisons = paired_comparisons(by_run, entries, splits, rng, n_resamples)
    curves, curve_sources = learning_curves(root, entries, *data['dev']) if include_curves and 'dev' in data else ([], [])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'evaluation_coverage.csv', coverage); write_csv(out / 'per_run.csv', per_run)
    write_csv(out / 'method_summary.csv', methods); write_csv(out / 'paired_comparisons.csv', comparisons)
    write_csv(out / 'per_output_diagnostics.csv.gz', all_diags)
    write_csv(out / 'order_diagnostics_per_run.csv', [order_diagnostics(by_run[entry['run'], split], entry, split)
              for split in splits for entry in entries if (entry['run'], split) in by_run])
    write_csv(out / 'learning_curves.csv', curves)
    latex_tables(out, methods, splits)
    write_error_tables(out, per_run, splits)
    plot_ab(out, curves)
    denominators = {split: {'all_pairs': len(examples), 'all_inputs': len(items),
                           'explicit_pairs': sum(any(g['contra'] for g in ex['gold_states'].values()) for ex in examples.values())}
                    for split, (examples, items) in data.items()}
    for row in denominators.values():
        row['fallback_pairs'] = row['all_pairs'] - row['explicit_pairs']
    provenance = {'status': 'partial' if missing else 'complete', 'generated_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'expected_models': 16, 'requested_splits': splits, 'evaluations_available': len(sources),
                  'evaluations_expected': len(entries)*len(splits), 'missing_evaluations': missing, 'sources': sources,
                  'learning_curve_sources': curve_sources,
                  'denominators': denominators, 'seed_sd': 'Sample standard deviation, ddof=1; unavailable for a single seed.',
                  'bootstrap': {'unit': 'story pair with both A/B orders kept together', 'resamples': n_resamples,
                                'rng_seed': 595, 'interval': 'percentile 95%',
                                'paired_comparisons': 'Paired story resampling of seed-averaged differences; observed seeds held fixed. This interval quantifies dataset uncertainty, not seed uncertainty.'},
                  'V': 'Frozen project answer + conflict + state-match metric, not semantic-review accuracy.',
                  'explicit_subset': 'At least one annotated pair has explicit contradictory states; selected pair may still use fallback. Separate verified_selected_* columns record this.',
                  'historical_runs_included': False, 'raw_test_predictions_generated': False,
                  'scorer_sha256': sha256(root / 'scripts/trip_common.py'),
                  'loader_sha256': sha256(root / 'scripts/trip_data.py'), 'script_sha256': sha256(Path(__file__))}
    dump_json(out / 'provenance.json', provenance)
    notes = ['Final analysis interface', f"Status: {provenance['status']}; {len(sources)}/{len(coverage)} model/split evaluations available.",
             'per_run.csv: full coverage, exact score cross-check, story-pair bootstrap intervals and subsets.',
             'error_breakdown_per_run.csv / error_breakdown_by_method.csv: disjoint first-failure counts; pooled counts repeat each ordered story per seed. Attribute percentages use state failures (C=1,V=0), not all C successes. Entity/value categories are conditional on earlier checks passing.',
             'order_diagnostics_per_run.csv / order_results_{dev,test}.tex: answer-letter counts and success on both display orders. Pair metrics require both responses to pass; they do not require identical explanation strings.',
             'method_summary.csv: seed means and sample SD; trained methods require 3 seeds. Base is a single deterministic evaluation with no seed SD.',
             'paired_comparisons.csv: second method minus first; story-paired CI holds observed seeds fixed, seed SD is separate.',
             'learning_curves.csv and ab_learning_curves.pdf: thin individual trajectories; thick means and SD bands only where all three seeds exist.',
             'final_results_{dev,test}.tex / final_subsets_{dev,test}.tex: generated booktabs tabulars; missing data is --, never invented.',
             'Dev uses an independent final evaluation when available, otherwise the fixed final-checkpoint evaluation. Inspect source_kind before comparing generation paths.',
             'The 214/108 dev partition is defined by available annotations, not by a claim that all gold labels are correct.',
             'Only clean IPC-isolated RL runs and standalone SFT baselines appear. Historical runs remain outside the main comparison.']
    (out / 'ANALYSIS_NOTES.txt').write_text('\n'.join(notes) + '\n')
    # Publish last, after all tables and figures are complete.
    marker = {'status': provenance['status'], 'completed_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'model_count': 16, 'evaluation_count': len(sources), 'expected_evaluation_count': len(coverage),
              'output_count': len(all_diags), 'splits': splits, 'test_evaluated': 'test' in data,
              'run_ids': [e['run'] for e in entries]}
    temp = out / 'completion.json.tmp'; dump_json(temp, marker); temp.replace(out / 'completion.json')
    return marker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', nargs='+', choices=('dev', 'test'), default=['dev'])
    p.add_argument('--evaluations', type=Path, default=ROOT / 'results/final/evaluations')
    p.add_argument('--out', type=Path, default=ROOT / 'results/final/analysis')
    p.add_argument('--allow-incomplete', action='store_true', help='Progress preview only; missing cells are -- and completion status is partial.')
    p.add_argument('--bootstrap-resamples', type=int, default=2000)
    p.add_argument('--skip-curves', action='store_true')
    args = p.parse_args()
    if len(set(args.splits)) != len(args.splits):
        p.error('Each split must be listed once.')
    if args.bootstrap_resamples < 100:
        p.error('--bootstrap-resamples must be at least 100.')
    try:
        result = run_analysis(ROOT, args.out, args.evaluations, args.splits, args.allow_incomplete,
                              args.bootstrap_resamples, not args.skip_curves)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
