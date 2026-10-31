"""Re-score saved development predictions and compare matched RL settings.

This checks the saved outputs, data, and configuration. It does not establish
that pre-fix training processes exchanged the correct weights.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import yaml

import trip_data
from trip_common import build_items, extract_json, score, split_thinking
from trip_data import load

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('accuracy', 'consistency', 'verif_strict')
METHODS = {
    'Answer reward': ['formal_answer_s1', 'grpo_answer_kl_s2', 'grpo_answer_kl_s3'],
    'Answer + conflict reward': [f'formal_conflict_s{i}' for i in (1, 2, 3)],
    'Full explanation reward': [f'formal_tiered_s{i}' for i in (1, 2, 3)],
    'SFT': [f'formal_sft_s{i}' for i in (1, 2, 3)],
    'SFT then answer RL': [f'formal_sft_answer_s{i}' for i in (1, 2, 3)],
}
CHECKS = {f'ipc_check_{short}_s1': (method, METHODS[method][0]) for short, method in
          [('answer', 'Answer reward'), ('conflict', 'Answer + conflict reward'),
           ('tiered', 'Full explanation reward')]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def story_text(text):
    start = text.index('Story A:')
    return text[start:text.index('\n\nOne of the two stories', start)].strip()


def flatten(obj, prefix=''):
    result = {}
    for key, value in obj.items():
        key = f'{prefix}.{key}' if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, key))
        else:
            result[key] = value
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(rows))
    labels = ['Correct answer', '+ correct conflict', '+ correct state']
    for offset, metric, label, color in zip((-.25, 0, .25), METRICS, labels,
                                           ('#2364AA', '#3DA5A0', '#E88C30')):
        bars = ax.bar(x+offset, [r[metric]*100 for r in rows], width=.23,
                      label=label, color=color)
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10)
    ax.set_xticks(x, ['Answer reward', 'Answer + conflict', 'Full explanation'])
    ax.set_ylabel('Percent of all development inputs')
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title('Rewarding the answer alone leaves explanations behind', pad=16)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=3, frameon=False)
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(out/f'post_fix_comparison.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ROOT,
                        help='Original experiment checkout containing outputs, data and recorded protocol')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    ROOT = args.source_root.resolve()
    trip_data.ORIG = str(ROOT/'data/orig/www_2s_new.json')
    args.out = args.out or ROOT/'results/formal/closeout_b'
    args.out.mkdir(parents=True, exist_ok=True)
    data = load('dev')
    examples = {r['example_id']: r for r in data}
    items = build_items(data)
    by_key = {(r['example_id'], r['swap']): r for r in items}
    by_story = {story_text(r['prompt']): r for r in items}
    assert len(by_story) == len(items) == 644
    rows, predictions = [], []
    configs = {}
    for method, names in [*METHODS.items(), *[(v[0], [k]) for k, v in CHECKS.items()]]:
        for name in names:
            sft = name.startswith('formal_sft_s')
            path = ROOT/(f'results/formal/sft/{name}_full_dev.jsonl' if sft else
                         f'outputs/{name}/val/200.jsonl')
            saved = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            assert len(saved) == 644, (name, len(saved))
            seen, totals = set(), dict.fromkeys(METRICS, 0)
            for old in saved:
                item = by_key[(old['example_id'], old['swap'])] if sft else by_story[story_text(old['input'])]
                key = (item['example_id'], item['swap'])
                assert key not in seen, (name, key)
                seen.add(key)
                raw = old['raw'] if sft else old['output']
                pred = extract_json(split_thinking(raw)[1])
                current = score(item, examples[item['example_id']], pred)
                assert old.get('gold_letter', old.get('gts')) == item['gold_letter']
                for metric in METRICS:
                    assert old[metric] == current[metric], (name, key, metric)
                    totals[metric] += current[metric]
                predictions.append(dict(run=name, example_id=key[0], swap=key[1],
                                        gold_letter=item['gold_letter'], raw=raw, pred=pred,
                                        **{k: current[k] for k in METRICS}))
            assert seen == set(by_key)
            row = dict(run=name, method=method,
                       evidence_group='post_fix_seed1' if name in CHECKS else
                       ('standalone_sft' if sft else 'historical_rl'),
                       n=len(saved), unique_inputs=len(seen), rescoring_mismatches=0,
                       source=str(path.relative_to(ROOT)), source_sha256=digest(path))
            row.update({k: totals[k]/len(saved) for k in METRICS})
            marker = ROOT/f'outputs/{name}/' / ('evaluated.json' if sft else 'formal_completed.json')
            if marker.exists():
                m = json.loads(marker.read_text())
                assert m['n'] == 644 and m['test_used'] is False
                for metric in METRICS:
                    assert abs(m[metric]-row[metric]) < 1e-12, (name, metric)
            rows.append(row)
            if not sft:
                config_path = ROOT/f'outputs/{name}/hydra/.hydra/config.yaml'
                configs[name] = flatten(yaml.safe_load(config_path.read_text()))

    # Compare the complete recorded configuration, allowing only run-specific
    # paths. The seed, model, reward and optimizer settings must match.
    library_key = 'ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH'
    allowed = {'ray_kwargs.ray_init._temp_dir', 'trainer.default_local_dir', library_key,
               'trainer.experiment_name', 'trainer.rollout_data_dir', 'trainer.validation_data_dir'}
    comparisons = []
    for name, (method, reference) in CHECKS.items():
        old, new = configs[reference], configs[name]
        changes = {k: [old.get(k), new.get(k)] for k in sorted(old.keys() | new.keys())
                   if old.get(k) != new.get(k)}
        assert set(changes) <= allowed, (name, changes)
        library_change = changes.get(library_key)
        if library_change:
            # Shell setup can repeat the same library directory. Record the
            # exact difference, including a trailing empty search-path entry.
            assert {p for p in library_change[0].split(':') if p} == {
                p for p in library_change[1].split(':') if p}
        comparisons.append(dict(run=name, reference=reference, matched_training_settings=True,
                                changed_keys=sorted(changes), library_path_change=library_change))
    protocol = json.loads((ROOT/'experiments/formal_protocol.json').read_text())
    files = ['scripts/trip_common.py', 'scripts/trip_data.py', 'scripts/verl_reward_trip.py',
             'data/rl/train.parquet', 'data/rl/dev.parquet', 'data/challenge/challenge_v1.jsonl']
    hashes = {p: {'current_sha256': digest(ROOT/p),
                  'recorded_sha256': protocol['source_hashes'][p]} for p in files}
    assert all(v['current_sha256'] == v['recorded_sha256'] for v in hashes.values())
    final = {r['run']: r for r in rows}
    verified = []
    for name, (method, reference) in CHECKS.items():
        r = dict(run=name, method=method, reference=reference, n=644, repeats=1)
        for metric in METRICS:
            r[metric] = final[name][metric]
            r[f'reference_{metric}'] = final[reference][metric]
            r[f'{metric}_delta_pp'] = 100*(final[name][metric]-final[reference][metric])
        verified.append(r)
    historical = []
    for method, names in METHODS.items():
        r = dict(method=method, completed_runs=3, evidence_group='standalone_sft' if method=='SFT' else 'historical_rl')
        for metric in METRICS:
            values = [final[name][metric] for name in names]
            r[metric+'_mean'] = statistics.mean(values)
            r[metric+'_sample_sd'] = statistics.stdev(values)
        historical.append(r)
    write_csv(args.out/'run_audit.csv', rows)
    write_csv(args.out/'post_fix_comparison.csv', verified)
    write_csv(args.out/'historical_comparison.csv', historical)
    plot_comparison(args.out, verified)
    (args.out/'final_predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in predictions))
    report = dict(status='complete', runs=len(rows), inputs=len(predictions), rescoring_mismatches=0,
                  dev_pairs=len(data), test_used=False, configuration_checks=comparisons,
                  protocol_hash_checks=hashes,
                  interpretation='Saved scores and matched settings verified. Pre-fix weight-transfer provenance remains unverified. Post-fix models are one seed per reward, not a replacement three-seed experiment.')
    (args.out/'integrity_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('status','runs','inputs','rescoring_mismatches','test_used')}))


if __name__ == '__main__':
    main()
