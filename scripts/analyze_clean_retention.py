"""Analyze the isolated three-seed C comparison without touching historical results.

Default: independent development evaluations plus development training curves.
Use --include-test explicitly after the final evaluation protocol is frozen.
This script reads predictions and annotations; it never runs a model or training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import tempfile

import numpy as np

from trip_common import build_items, extract_json, score, split_thinking, well_formed
from trip_data import load

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('accuracy', 'consistency', 'verif_strict')
DEFAULT_RUNS = [f'ipc_check_sft_answer_s{seed}' for seed in (1, 2, 3)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def mean_sd(values):
    return {'mean': statistics.mean(values),
            'sample_sd': statistics.stdev(values) if len(values) > 1 else None}


def parse_runs(names):
    result = {}
    for name in names:
        match = re.fullmatch(r'[A-Za-z0-9_-]+_s([123])', name)
        if not match or name.startswith('formal_sft_answer_'):
            raise ValueError('Use isolated continuation names ending in _s1/_s2/_s3, not historical formal_sft_answer runs')
        seed = int(match.group(1))
        if seed in result:
            raise ValueError('Each seed must occur exactly once')
        result[seed] = name
    if set(result) != {1, 2, 3}:
        raise ValueError('The final comparison requires seeds 1, 2, and 3')
    return result


def context_for(split):
    examples = {row['example_id']: row for row in load(split)}
    items = build_items(list(examples.values()), 'full')
    return {'examples': examples,
            'items': {(row['example_id'], row['swap']): row for row in items},
            'prompts': {row['prompt']: row for row in items}}


def rescore(rows, context):
    found = {}
    parse_fail = format_fail = 0
    for row in rows:
        if 'example_id' in row:
            key = row['example_id'], row['swap']
            item = context['items'][key]
            raw = row['raw']
        else:
            prompt = row['input'].removeprefix('user\n').removesuffix('\nassistant\n<think>\n\n</think>\n\n')
            item = context['prompts'][prompt]
            key = item['example_id'], item['swap']
            raw = row['output']
        if key in found:
            raise ValueError(f'Duplicate input: {key}')
        if row.get('gold_letter', row.get('gts', item['gold_letter'])) != item['gold_letter']:
            raise ValueError(f'Gold answer mismatch: {key}')
        obj = extract_json(split_thinking(raw)[1])
        recomputed = score(item, context['examples'][item['example_id']], obj)
        if any(recomputed[metric] != row[metric] for metric in METRICS):
            raise ValueError(f'Stored scores disagree with independent rescoring: {key}')
        if row.get('n_tokens', 0) > 512:
            raise ValueError(f'Output exceeds frozen 512-token maximum: {key}')
        parse_fail += obj is None
        format_fail += not well_formed(obj)
        found[key] = row
    if found.keys() != context['items'].keys():
        raise ValueError(f'Coverage mismatch: {len(found)} / {len(context["items"])}')
    values = {'n': len(rows), **{metric: statistics.mean(float(row[metric]) for row in rows) for metric in METRICS},
              'parse_fail': parse_fail, 'format_fail': format_fail,
              'truncated': sum(row['truncated'] for row in rows) if all('truncated' in row for row in rows) else None}
    return values, found


def read_endpoint(run, split, evaluation_dir, context):
    predictions = evaluation_dir / f'{run}_full_{split}.jsonl'
    summary_path = predictions.with_suffix('.summary.json')
    evidence = {'run': run, 'split': split, 'predictions': display_path(predictions),
                'summary': display_path(summary_path), 'status': 'pending'}
    if not predictions.exists() or not summary_path.exists():
        return evidence, None, None
    try:
        summary = json.loads(summary_path.read_text())
        if summary.get('status') != 'complete' or not summary.get('complete_pair_coverage'):
            raise ValueError('Final wrapper has not verified this evaluation as complete')
        if summary.get('name') != run or summary.get('split') != split or summary.get('mode') != 'full' or summary.get('thinking'):
            raise ValueError('Evaluation name, split, mode, or thinking configuration differs')
        model = Path(summary.get('model', ''))
        expected_dir = 'hf_model' if run.startswith('formal_sft_s') else 'hf_step200'
        if model.parent.name != run or model.name != expected_dir:
            raise ValueError('Evaluation points to a different checkpoint')
        # The frozen final wrapper records the exact generation configuration.
        metadata = {**summary, **summary.get('evaluation_config', {})}
        if (metadata.get('run') != run or metadata.get('split') != split
                or metadata.get('model') != str(model) or metadata.get('thinking') is not False):
            raise ValueError('Final wrapper configuration does not match this endpoint')
        cap = metadata.get('max_tokens', metadata.get('max_new_tokens'))
        if cap != 512:
            raise ValueError('Recorded generation maximum differs from 512')
        if metadata.get('backend') != 'vllm' or metadata.get('greedy') is not True or metadata.get('tp') != 1:
            raise ValueError('Independent endpoint backend or decoding differs')
        rows = [json.loads(line) for line in predictions.read_text().splitlines() if line.strip()]
        values, indexed = rescore(rows, context)
        if summary.get('n') != values['n']:
            raise ValueError('Summary count differs from full prediction coverage')
        if any(abs(summary[metric] - values[metric]) > 1e-10 for metric in METRICS):
            raise ValueError('Summary means disagree with rescored predictions')
        if summary.get('predictions_sha256') != digest(predictions):
            raise ValueError('Final prediction hash differs from the verified wrapper record')
        evidence.update(status='complete', n=values['n'], prediction_sha256=digest(predictions),
                        summary_sha256=digest(summary_path), configured_max_tokens=cap,
                        backend_recorded=metadata.get('backend'), generation_metadata_complete=cap is not None)
        return evidence, values, indexed
    except (OSError, ValueError, TypeError, KeyError) as error:
        evidence.update(status='invalid_or_incomplete', reason=str(error))
        return evidence, None, None


def compare_predictions(before, after):
    if before.keys() != after.keys():
        raise ValueError('Before and after input identities differ')
    pair_ids = sorted({key[0] for key in before})
    if set(before) != {(pair, order) for pair in pair_ids for order in (0, 1)}:
        raise ValueError('Each story pair must contain both presentation orders')
    row, paired_differences = {}, {}
    for metric in METRICS:
        initial = sum(before[key][metric] for key in before)
        final = sum(after[key][metric] for key in before)
        lost = sum(bool(before[key][metric]) and not after[key][metric] for key in before)
        gained = sum(not before[key][metric] and bool(after[key][metric]) for key in before)
        row.update({metric + '_before': initial / len(before), metric + '_after': final / len(before),
                    metric + '_delta_pp': 100 * (final - initial) / len(before),
                    metric + '_lost': lost, metric + '_gained': gained,
                    metric + '_retained_given_correct': (initial - lost) / initial if initial else None})
        paired_differences[metric] = np.asarray([
            statistics.mean(after[pair, order][metric] - before[pair, order][metric] for order in (0, 1))
            for pair in pair_ids], dtype=float)
    for when in ('before', 'after'):
        answer = row['accuracy_' + when]
        row['verif_given_answer_' + when] = row['verif_strict_' + when] / answer if answer else None
        conflict = row['consistency_' + when]
        row['verif_given_conflict_' + when] = row['verif_strict_' + when] / conflict if conflict else None
    return row, pair_ids, paired_differences


def fixed_pair_state_comparison(before, after):
    """Hold inputs, correct answers and selected gold conflict pairs fixed."""
    if before.keys() != after.keys():
        raise ValueError('Before and after input identities differ')
    selected = []
    for key in before:
        if not (before[key]['consistency'] and after[key]['consistency']):
            continue
        pairs = []
        for endpoint in (before[key], after[key]):
            pred = extract_json(split_thinking(endpoint['raw'])[1])
            pairs.append(tuple(int(pred['conflict'][k]) for k in (0, 1)))
        if pairs[0] == pairs[1]:
            selected.append(key)
    return dict(same_correct_pair_n=len(selected),
                same_correct_pair_V_before=sum(before[k]['verif_strict'] for k in selected),
                same_correct_pair_V_after=sum(after[k]['verif_strict'] for k in selected))


def bootstrap_changes(seed_differences, samples=2000, seed=595):
    """Sample story pairs jointly across metrics and fixed trained seeds."""
    if samples < 1:
        raise ValueError('Bootstrap sample count must be positive')
    effects = np.asarray([[entry[metric] for metric in METRICS] for entry in seed_differences]).mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, samples, 256):
        indices = rng.integers(0, effects.shape[1], size=(min(256, samples - start), effects.shape[1]))
        draws.append(effects[:, indices].mean(axis=2))
    distributions = np.concatenate(draws, axis=1) * 100
    return {metric: {'low_pp': float(np.quantile(distributions[index], .025)),
                     'high_pp': float(np.quantile(distributions[index], .975))}
            for index, metric in enumerate(METRICS)}


def collect_split(split, run_names, evaluation_dir, context, bootstrap_samples, bootstrap_seed):
    rows, evidence, effects = [], [], []
    common_pairs = None
    for seed, continuation in sorted(run_names.items()):
        initial = f'formal_sft_s{seed}'
        before_evidence, before_scores, before = read_endpoint(initial, split, evaluation_dir, context)
        after_evidence, after_scores, after = read_endpoint(continuation, split, evaluation_dir, context)
        evidence.extend((before_evidence, after_evidence))
        if before is None or after is None:
            rows.append({'seed': seed, 'run': continuation, 'split': split, 'status': 'pending'})
            continue
        changes, pair_ids, differences = compare_predictions(before, after)
        changes.update(fixed_pair_state_comparison(before, after))
        if common_pairs is not None and pair_ids != common_pairs:
            raise ValueError('The three seeds have different story sets')
        common_pairs = pair_ids
        effects.append(differences)
        rows.append({'seed': seed, 'run': continuation, 'split': split, 'status': 'complete',
                     'n': before_scores['n'], **changes,
                     'parse_fail_before': before_scores['parse_fail'], 'parse_fail_after': after_scores['parse_fail'],
                     'truncated_before': before_scores['truncated'], 'truncated_after': after_scores['truncated']})
    complete = [row for row in rows if row['status'] == 'complete']
    summary = {'split': split, 'complete_seeds': len(complete), 'required_seeds': 3,
               'status': 'complete' if len(complete) == 3 else 'pending', 'endpoint_evidence': evidence}
    if len(complete) == 3:
        summary['n_story_pairs'] = len(common_pairs)
        summary['n_inputs_per_seed'] = len(context['items'])
        columns = [metric + suffix for metric in METRICS for suffix in ('_before', '_after', '_delta_pp')]
        columns += ['verif_strict_retained_given_correct', 'verif_given_answer_before', 'verif_given_answer_after',
                    'verif_given_conflict_before', 'verif_given_conflict_after']
        summary['seed_statistics'] = {column: mean_sd([row[column] for row in complete]) for column in columns
                                     if all(row[column] is not None for row in complete)}
        summary['paired_story_bootstrap_95pct'] = bootstrap_changes(effects, bootstrap_samples, bootstrap_seed)
        summary['bootstrap'] = {'samples': bootstrap_samples, 'seed': bootstrap_seed,
                                'unit': 'story pair; both orders together; common resampling across fixed model seeds'}
    return rows, summary


def collect_training_curves(run_names, context):
    rows, issues = [], []
    for seed, run in sorted(run_names.items()):
        for path in sorted((ROOT / 'outputs' / run / 'val').glob('*.jsonl'), key=lambda value: int(value.stem)):
            try:
                predictions = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                values, _ = rescore(predictions, context)
                rows.append({'run': run, 'seed': seed, 'step': int(path.stem), **values,
                             'source': display_path(path), 'sha256': digest(path)})
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append({'source': display_path(path), 'reason': str(error)})
    return rows, issues


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row)) or ['status']
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def latex_table(summaries):
    completed = [value for value in summaries.values() if value['status'] == 'complete']
    if not completed:
        return None
    lines = [r'\begin{table}[t]', r'\centering', r'\small', r'\begin{tabular}{lrrr}', r'\toprule',
             r'Split & SFT $V$ & SFT+RL $V$ & $\Delta V$ \\', r'\midrule']
    for result in completed:
        stats = result['seed_statistics']
        values = []
        for key in ('verif_strict_before', 'verif_strict_after', 'verif_strict_delta_pp'):
            scale = 1 if key.endswith('_pp') else 100
            values.append(f'${scale * stats[key]["mean"]:.2f} \\pm {scale * stats[key]["sample_sd"]:.2f}$')
        lines.append(result['split'].capitalize() + ' & ' + ' & '.join(values) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{Independent endpoint verification scores (\%) and changes (percentage points), with mean $\pm$ sample standard deviation across three seeds. Each SFT model is paired with its own isolated answer-reward continuation.}',
              r'\label{tab:c-retention}', r'\end{table}']
    for result in completed:
        stats = result['seed_statistics']
        interval = result['paired_story_bootstrap_95pct']['verif_strict']
        lines.append(f'On {result["split"]}, the paired mean change in $V$ is '
                     f'{stats["verif_strict_delta_pp"]["mean"]:+.2f} percentage points '
                     f'(95\\% story-pair bootstrap interval: [{interval["low_pp"]:+.2f}, {interval["high_pp"]:+.2f}]).')
    return '\n'.join(lines) + '\n'


def transition_table(rows, split):
    if len(rows) != 3 or {r['seed'] for r in rows} != {1, 2, 3} or any(r['status'] != 'complete' for r in rows):
        return r'\emph{Paired transitions await all three seeds.}' + '\n'
    lines = [r'\begin{table}[t]', r'\centering\small', r'\begin{tabular}{rrrrr}', r'\toprule',
             r'Seed & Initial $V$ & Lost & Gained & Retention (\%)\\', r'\midrule']
    for r in sorted(rows, key=lambda r: r['seed']):
        initial = round(r['verif_strict_before'] * r['n'])
        lost, gained = r['verif_strict_lost'], r['verif_strict_gained']
        retained = r['verif_strict_retained_given_correct']
        rate = f'{100*retained:.1f}' if retained is not None else '--'
        lines.append(f"{r['seed']} & {initial} & {lost} & {gained} & {rate}" + r' \\')
    lines += [r'\bottomrule\end{tabular}',
              r'\caption{Paired SFT-to-RL transitions on ' + str(rows[0]['n']) + f' {split} inputs per seed. '
              r'Initial $V$, Lost and Gained are output counts. Retention is the fraction of initial $V$ successes '
              r'that still pass after continuation; newly gained successes are excluded from its numerator.}'
              r'\label{tab:c-transitions-' + split + '}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def plot_training(out, rows):
    if any(not {0, 200}.issubset({row['step'] for row in rows if row['seed'] == seed}) for seed in (1, 2, 3)):
        return False
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'trip_final_c_mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(4.8, 3.5))
    for seed, color in zip((1, 2, 3), ('#2364aa', '#eb8b23', '#248c66')):
        selected = [row for row in rows if row['seed'] == seed]
        axis.plot([row['step'] for row in selected], [100 * row['verif_strict'] for row in selected],
                  marker='o', markersize=3, color=color, label=f'Seed {seed}')
    axis.set(xlabel='Answer-reward RL step', ylabel='Development V (%)', ylim=(0, 100), xlim=(0, 200))
    axis.grid(alpha=.2)
    axis.spines[['top', 'right']].set_visible(False)
    axis.legend(frameon=False)
    fig.tight_layout()
    for extension in ('pdf', 'png'):
        fig.savefig(out / f'c_retention_dev.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs=3, default=DEFAULT_RUNS)
    parser.add_argument('--eval-dir', type=Path, default=ROOT / 'results/final/evaluations')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/final/c_retention')
    parser.add_argument('--include-test', action='store_true')
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=595)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1:
        parser.error('--bootstrap-samples must be positive')
    run_names = parse_runs(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    previous_path = args.out / 'analysis.json'
    if previous_path.exists() and json.loads(previous_path.read_text()).get('run_names') != run_names_as_json(run_names):
        raise ValueError('Output directory belongs to different runs; select a new --out directory')
    contexts = {'dev': context_for('dev')}
    # An early progress-only invocation should not open test annotations merely
    # because the caller requested a future test table with no predictions yet.
    test_started = any((args.eval_dir / f'{run}_full_test.summary.json').exists()
                       for run in list(run_names.values()) + [f'formal_sft_s{seed}' for seed in (1, 2, 3)])
    if args.include_test and test_started:
        contexts['test'] = context_for('test')
    summaries = {}
    for split, context in contexts.items():
        rows, summary = collect_split(split, run_names, args.eval_dir, context,
                                      args.bootstrap_samples, args.bootstrap_seed)
        summaries[split] = summary
        write_csv(args.out / f'{split}_retention.csv', rows)
        (args.out / f'c_transitions_{split}.tex').write_text(transition_table(rows, split))
    if args.include_test and 'test' not in contexts:
        summaries['test'] = {'split': 'test', 'complete_seeds': 0, 'required_seeds': 3,
                             'status': 'pending', 'reason': 'No final test evaluations exist; test annotations not loaded'}
        write_csv(args.out / 'test_retention.csv', [{'seed': seed, 'run': run, 'split': 'test', 'status': 'pending'}
                                                  for seed, run in sorted(run_names.items())])
        (args.out / 'c_transitions_test.tex').write_text(r'\emph{Paired transitions await all three seeds.}' + '\n')
    curves, curve_issues = collect_training_curves(run_names, contexts['dev'])
    write_csv(args.out / 'training_curves_dev.csv', curves)
    table = latex_table(summaries)
    table_path = args.out / 'c_retention_results.tex'
    if table:
        table_path.write_text(table)
    elif table_path.exists():
        # A result that no longer verifies must not survive as a stale paper table.
        table_path.unlink()
    plotted = plot_training(args.out, curves) if not args.skip_plots else False
    report = {'run_names': run_names_as_json(run_names), 'evaluation_dir': display_path(args.eval_dir),
              'test_requested': args.include_test, 'test_used': 'test' in contexts,
              'summaries': summaries, 'training_curve_issues': curve_issues,
              'paper_table_available': table is not None, 'paper_curve_available': plotted,
              'scorer_sha256': digest(ROOT / 'scripts/trip_common.py'),
              'primary_comparison': 'independent SFT versus independent final continuation under the same evaluator',
              'trajectory_role': 'development only; trainer step zero is never a test baseline',
              'historical_results_used': False}
    previous_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(args.out), 'test_used': 'test' in contexts,
                      'completed_seeds': {split: value['complete_seeds'] for split, value in summaries.items()}}, indent=2))
    return 2 if args.require_complete and any(value['status'] != 'complete' for value in summaries.values()) else 0


def run_names_as_json(names):
    return {str(seed): name for seed, name in sorted(names.items())}


if __name__ == '__main__':
    raise SystemExit(main())
