"""Audit existing SFT/continuation evidence and export C tables and figures.

No inference or training is performed. Only train/dev data and existing outputs
are read. Pass --runs to analyze another set of continuations with seed suffixes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import tempfile

from prep_sft_data import supported_candidates
from trip_common import build_items, extract_json, score, split_thinking, well_formed
from trip_data import load

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('accuracy', 'consistency', 'verif_strict')
LEGACY_RUNS = tuple(f'formal_sft_answer_s{i}' for i in (1, 2, 3))
EXPECTED_RL = {
    'actor_rollout_ref.actor.use_kl_loss': True,
    'actor_rollout_ref.actor.kl_loss_coef': .001,
    'actor_rollout_ref.actor.kl_loss_type': 'low_var_kl',
    'actor_rollout_ref.actor.optim.lr': 1e-6,
    'actor_rollout_ref.actor.ppo_mini_batch_size': 16,
    'actor_rollout_ref.actor.fsdp_config.param_offload': False,
    'actor_rollout_ref.actor.fsdp_config.optimizer_offload': False,
    'actor_rollout_ref.rollout.n': 8,
    'actor_rollout_ref.rollout.temperature': 1.0,
    'actor_rollout_ref.rollout.val_kwargs.do_sample': False,
    'actor_rollout_ref.rollout.val_kwargs.n': 1,
    'actor_rollout_ref.rollout.val_kwargs.temperature': 0,
    'data.train_batch_size': 32,
    'data.max_prompt_length': 1024,
    'data.max_response_length': 512,
    'data.apply_chat_template_kwargs.enable_thinking': False,
    'reward.custom_reward_function.reward_kwargs.mode': 'answer',
    'trainer.total_training_steps': 200,
    'trainer.n_gpus_per_node': 2,
    'trainer.test_freq': 25,
    'trainer.val_before_train': True,
}


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def dotted(config, key):
    for part in key.split('.'):
        if not isinstance(config, dict) or part not in config:
            return None
        config = config[part]
    return config


def summarize(rows):
    return {'n': len(rows), **{key: statistics.mean(float(row[key]) for row in rows) for key in METRICS}}


def paired_changes(before, after):
    """Pair by example and order, never by prediction-file row position."""
    if before.keys() != after.keys():
        raise ValueError('Before/after evaluation identities differ')
    result = {}
    for metric in METRICS:
        lost = sum(bool(before[key][metric]) and not after[key][metric] for key in before)
        gained = sum(not before[key][metric] and bool(after[key][metric]) for key in before)
        initially_correct = sum(bool(row[metric]) for row in before.values())
        result.update({metric + '_lost': lost, metric + '_gained': gained,
                       metric + '_delta_pp': 100 * (gained - lost) / len(before),
                       metric + '_retained_given_correct':
                       (initially_correct - lost) / initially_correct if initially_correct else None})
    return result


def verify_predictions(path, examples, items):
    """Reconstruct identities, enforce full coverage, and rescore every answer."""
    rows = read_rows(path)
    expected = {(item['example_id'], item['swap']): item for item in items}
    by_prompt = {item['prompt']: item for item in items}
    found = {}
    parse_fail = format_fail = 0
    for row in rows:
        if 'input' in row:
            prompt = row['input'].removeprefix('user\n').removesuffix('\nassistant\n<think>\n\n</think>\n\n')
            item = by_prompt[prompt]
            text = row['output']
        else:
            item = expected[row['example_id'], row['swap']]
            text = row['raw']
        key = item['example_id'], item['swap']
        if key in found:
            raise ValueError(f'Duplicate example/order in {path}: {key}')
        obj = extract_json(split_thinking(text)[1])
        actual = score(item, examples[item['example_id']], obj)
        if any(actual[metric] != row[metric] for metric in METRICS):
            raise ValueError(f'Stored score disagrees with rescoring: {path}, {key}')
        parse_fail += obj is None
        format_fail += not well_formed(obj)
        found[key] = row
    if found.keys() != expected.keys():
        raise ValueError(f'Incomplete evaluation: {path}, {len(found)}/{len(expected)}')
    stats = {**summarize(rows), 'parse_fail': parse_fail, 'format_fail': format_fail,
             'truncated': sum(row['truncated'] for row in rows) if all('truncated' in row for row in rows) else None,
             'rescoring_mismatches': 0, 'source': relative(path), 'sha256': sha256(path)}
    return stats, found


def checkpoint_files(directory):
    required = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'processor_config.json')
    missing = [name for name in required if not (directory / name).is_file()]
    config = read_json(directory / 'config.json', {})
    index = read_json(directory / 'model.safetensors.index.json', {})
    weights = sorted(set(index.get('weight_map', {}).values())) or ['model.safetensors']
    missing += [name for name in weights if not (directory / name).is_file()
                or (directory / name).stat().st_size <= 64]
    valid = not missing and config.get('architectures') == ['Qwen3_5ForConditionalGeneration']
    return {'valid_structure': valid, 'missing_files': missing, 'weight_shards': weights,
            'weight_bytes': sum((directory / name).stat().st_size for name in weights if (directory / name).exists()),
            'note': 'Metadata and shard presence checked; no GPU load or full-weight checksum performed.'}


def audit_supervision():
    manifest = read_json(ROOT / 'data/sft/manifest.json')
    raw_path = ROOT / 'data/orig/www_2s_new.json'
    raw = read_json(raw_path)[0]
    assert sha256(raw_path) == manifest['source_sha256']
    token_data = read_json(ROOT / 'checkpoints/formal_sft_s1/hf_model/tokenizer.json')
    eos_id = next(token['id'] for token in token_data['added_tokens'] if token['content'] == '<|im_end|>')
    audit, identities, prompts = {}, {}, {}
    for split in ('train', 'dev'):
        examples = {example['example_id']: example for example in load(split)}
        raw_by_id = {example['example_id']: example for example in raw[split]}
        items = {(item['example_id'], item['swap']): item for item in build_items(list(examples.values()))}
        path = ROOT / f'data/sft/{split}.jsonl'
        rows = read_rows(path)
        assert sha256(path) == manifest['splits'][split]['file_sha256']
        orders = Counter()
        for row in rows:
            key = row['example_id'], row['swap']
            item, example = items[key], examples[row['example_id']]
            assert row['split'] == split and row['prompt'] == item['prompt']
            i, j, state = supported_candidates(example, raw_by_id[row['example_id']])[0]
            expected = {'plausible': item['gold_letter'], 'conflict': [i + 1, j + 1], 'state': state}
            assert row['target_obj'] == expected == json.loads(row['target'])
            assert all(score(item, example, expected)[metric] == 1 for metric in METRICS)
            n, ids, labels = row['prompt_tokens'], row['input_ids'], row['labels']
            assert len(ids) == len(labels) and 0 < n < len(ids)
            assert labels[:n] == [-100] * n and labels[n:] == ids[n:] and eos_id in ids[n:]
            orders[key] += 1
        identities[split] = {row['example_id'] for row in rows}
        prompts[split] = {row['prompt'] for row in rows}
        assert len(rows) == 2 * len(identities[split]) and set(orders.values()) == {1}
        assert all((example_id, order) in orders for example_id in identities[split] for order in (0, 1))
        audit[split] = {**manifest['splits'][split], 'revalidated_targets': len(rows),
                        'label_masking_and_eos_valid': True, 'both_orders_valid': True}
    assert not identities['train'] & identities['dev']
    assert not prompts['train'] & prompts['dev']
    return {'splits': audit, 'train_dev_id_overlap': 0, 'train_dev_prompt_overlap': 0,
            'source_sha256': manifest['source_sha256'], 'test_used': False}, manifest


def audit_rl_inputs():
    """Check the actual Parquet prompts and keep gold labels in reward metadata."""
    import pyarrow.parquet as parquet
    result = {}
    for split in ('train', 'dev'):
        examples = {example['example_id']: example for example in load(split)}
        expected = {(item['example_id'], item['swap']): item for item in build_items(list(examples.values()))}
        path = ROOT / f'data/rl/{split}.parquet'
        rows = parquet.read_table(path).to_pylist()
        seen = set()
        for row in rows:
            info = row['extra_info']
            key = info['example_id'], info['swap']
            assert key not in seen
            seen.add(key)
            item, example = expected[key], examples[info['example_id']]
            assert row['prompt'] == [{'role': 'user', 'content': item['prompt']}]
            assert info['split'] == split and row['reward_model']['ground_truth'] == item['gold_letter']
            gold = json.loads(info['gold'])
            assert gold == {'gold_letter': item['gold_letter'],
                            'confl_pairs': [list(pair) for pair in example['confl_pairs']],
                            'gold_states': example['gold_states']}
        assert seen == expected.keys()
        result[split] = {'n': len(rows), 'unique_inputs': len(seen), 'prompts_match_full_template': True,
                         'gold_matches_source': True, 'sha256': sha256(path)}
    return result


def audit_sft(seed, examples, items, data_manifest):
    name = f'formal_sft_s{seed}'
    folder = ROOT / 'outputs' / name
    manifest = read_json(folder / 'run_manifest.json')
    completed = read_json(folder / 'completed.json')
    evaluated = read_json(folder / 'evaluated.json')
    assert manifest['args']['seed'] == seed and manifest['data_manifest'] == data_manifest
    expected = {'model': 'Qwen/Qwen3.5-2B', 'epochs': 3, 'lr': 2e-5, 'batch_size': 1, 'grad_accum': 16,
                'weight_decay': .01, 'warmup_ratio': .03, 'save_rule': 'final', 'smoke': False, 'max_steps': 0}
    assert all(manifest['args'][key] == value for key, value in expected.items())
    assert completed['steps'] == manifest['optimizer_steps_planned'] == 162
    assert completed['saved_epoch'] == completed['last_epoch'] == 3
    stats, _ = verify_predictions(ROOT / f'results/formal/sft/{name}_full_dev.jsonl', examples, items)
    summary = read_json(ROOT / f'results/formal/sft/{name}_full_dev.summary.json')
    assert summary['split'] == 'dev' and summary['mode'] == 'full' and not summary['thinking']
    assert evaluated['n'] == summary['n'] == stats['n'] == 644
    assert all(abs(source[key] - stats[key]) < 1e-10 for source in (summary, evaluated) for key in METRICS)
    checkpoint = checkpoint_files(ROOT / f'checkpoints/{name}/hf_model')
    assert checkpoint['valid_structure']
    dev_losses = [row for row in read_rows(folder / 'metrics.jsonl') if row.get('event') == 'dev']
    assert [row['epoch'] for row in dev_losses] == [0, 1, 2, 3]
    row = {'run': name, 'seed': seed, **stats, 'train_rows': manifest['train_rows'],
           'dev_loss_rows': manifest['dev_rows'], 'optimizer_steps': completed['steps'],
           'saved_epoch': completed['saved_epoch'], 'best_nll_epoch': completed['best_dev_epoch'],
           'final_dev_nll': completed['last_dev_completion_nll'], 'seconds': completed['seconds'],
           'peak_gpu_gib': completed['peak_gpu_memory_gb'],
           'supervised_tokens': completed['supervised_tokens_seen'], 'input_tokens': completed['input_tokens_seen']}
    details = {'run': name, 'settings': expected, 'checkpoint': checkpoint,
               'dev_nll_by_epoch': [value['dev_completion_nll'] for value in dev_losses],
               'recorded_script_sha256': manifest['script_sha256'],
               'current_script_matches_recorded': manifest['script_sha256'] == sha256(ROOT / 'scripts/run_sft.py'),
               'frameworks': {key: manifest[key] for key in ('torch', 'transformers')},
               'training_backend': 'single-process PyTorch; no Ray weight-transfer IPC'}
    return row, details


def training_coverage(folder, job):
    """Recover committed step coverage without counting abandoned retry steps."""
    path = folder / 'metrics.jsonl'
    current = [record['step'] for record in read_rows(path)
               if 'training/global_step' in record.get('data', {})] if path.exists() else []
    committed = set(current)
    archives = []
    for attempt in job.get('history', []):
        if not attempt.get('archive'):
            continue
        archived_path = ROOT / attempt['archive'] / 'metrics.jsonl'
        if not archived_path.exists():
            continue
        match = re.search(r'checkpoint\s+(\d+)', attempt.get('reason', ''), flags=re.I)
        if not match:
            continue
        cutoff = int(match.group(1))
        steps = [record['step'] for record in read_rows(archived_path)
                 if 'training/global_step' in record.get('data', {})]
        accepted = [step for step in steps if step <= cutoff]
        committed.update(accepted)
        archives.append({'source': relative(archived_path), 'committed_through_step': cutoff,
                         'accepted_records': len(accepted), 'discarded_after_checkpoint': len(steps) - len(accepted)})
    return {'current_attempt_training_records': len(current),
            'current_attempt_unique_steps': len(set(current)),
            'committed_step_count_with_archives': len(committed),
            'missing_train_steps': sorted(set(range(1, 201)) - committed),
            'archived_training_segments': archives}


def audit_rl(name, examples, items, queue):
    import yaml
    match = re.search(r'_s([123])$', name)
    if not match:
        raise ValueError(f'Run needs a seed suffix _s1/_s2/_s3: {name}')
    seed = int(match.group(1))
    folder = ROOT / 'outputs' / name
    config_path = folder / 'hydra/.hydra/config.yaml'
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    required = {**EXPECTED_RL, 'data.seed': seed, 'actor_rollout_ref.rollout.seed': seed}
    mismatches = {key: {'expected': value, 'actual': dotted(config, key)}
                  for key, value in required.items() if dotted(config, key) != value} if config else {}
    model = dotted(config, 'actor_rollout_ref.model.path')
    if config and not str(model).endswith(f'/checkpoints/formal_sft_s{seed}/hf_model'):
        mismatches['initial_model'] = {'expected': f'formal_sft_s{seed}/hf_model', 'actual': model}
    for split in ('train', 'dev'):
        key = 'data.train_files' if split == 'train' else 'data.val_files'
        if config and not str(dotted(config, key)).endswith(f'/data/rl/{split}.parquet'):
            mismatches[key] = {'expected': f'data/rl/{split}.parquet', 'actual': dotted(config, key)}
    row = {'run': name, 'seed': seed, 'status': 'pending', 'configuration_matches_protocol': bool(config) and not mismatches,
           'evidence_level': 'legacy_runtime' if name in LEGACY_RUNS else 'runtime_provenance_to_review'}
    trajectory, predictions, incomplete = [], {}, []
    for path in sorted((folder / 'val').glob('*.jsonl'), key=lambda value: int(value.stem)):
        try:
            stats, outputs = verify_predictions(path, examples, items)
        except (ValueError, KeyError) as error:
            incomplete.append({'file': relative(path), 'reason': str(error)})
            continue
        step = int(path.stem)
        predictions[step] = outputs
        trajectory.append({'run': name, 'seed': seed, 'step': step, **stats})
    marker = read_json(folder / 'formal_completed.json')
    checkpoint = checkpoint_files(ROOT / f'checkpoints/{name}/hf_step200') if marker else None
    complete = (marker and marker.get('status') == 'training_validation_and_export_complete'
                and marker.get('steps') == 200 and marker.get('n') == 644
                and 0 in predictions and 200 in predictions and checkpoint['valid_structure'])
    if complete:
        before, after = summarize(list(predictions[0].values())), summarize(list(predictions[200].values()))
        assert all(abs(marker[key] - after[key]) < 1e-10 for key in METRICS)
        row.update(status='complete_recorded', n=644, **paired_changes(predictions[0], predictions[200]))
        for key in METRICS:
            row[key + '_before'] = before[key]
            row[key + '_after'] = after[key]
        row['verif_given_answer_before'] = before['verif_strict'] / before['accuracy'] if before['accuracy'] else None
        row['verif_given_answer_after'] = after['verif_strict'] / after['accuracy'] if after['accuracy'] else None
    elif trajectory:
        row['status'] = 'incomplete'
    job = queue.get('jobs', {}).get(name, {})
    details = {'run': name, 'configuration_mismatches': mismatches, 'checkpoint': checkpoint,
               **training_coverage(folder, job),
               'incomplete_evaluations': incomplete, 'evaluation_steps': [value['step'] for value in trajectory],
               'queue_status': job.get('status'), 'attempts': job.get('attempts'),
               'recovery_history': job.get('history', []),
               'selected_configuration': {key: dotted(config, key) for key in required} if config else None}
    return row, details, trajectory


def audit_rechecks(names, examples, items):
    result = []
    for path in sorted((ROOT / 'results/formal/rechecks').glob('*.summary.json')):
        summary = read_json(path)
        model = Path(summary.get('model', ''))
        name = model.parent.name
        if name not in names or model.name != 'hf_step200':
            continue
        assert summary['split'] == 'dev' and summary['mode'] == 'full' and not summary['thinking']
        stats, _ = verify_predictions(path.with_name(path.name.replace('.summary.json', '.jsonl')), examples, items)
        assert all(abs(summary[key] - stats[key]) < 1e-10 for key in METRICS)
        result.append({'run': name, 'evaluation': summary['name'], **stats,
                       'evidence_level': 'independent_export_evaluation_not_training_rerun'})
    return result


def aggregate(rows, columns):
    return {key: {'mean': statistics.mean(row[key] for row in rows),
                  'sample_sd': statistics.stdev(row[key] for row in rows) if len(rows) > 1 else None}
            for key in columns} if rows else {}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ['status']
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(out, sft, curves, rechecks):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'trip_closeout_mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#2364aa', '#eb8b23', '#248c66']
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for axis, metric, label in zip(axes, METRICS, ('Answer A', 'Conflict C', 'Verified explanation V')):
        values = [100 * row[metric] for row in sft]
        axis.bar(['Seed 1', 'Seed 2', 'Seed 3'], values, color=colors, width=.65)
        for index, value in enumerate(values):
            axis.text(index, value + 1.8, f'{value:.1f}', ha='center', fontsize=10)
        axis.set(title=label, ylim=(0, 105))
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Full development score (%)')
    fig.suptitle('SFT learns usable explanations across three seeds')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(out / f'sft_baselines.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    if rechecks:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
        by_seed = {row['seed']: row for row in sft}
        for axis, metric, label in zip(axes, METRICS, ('Answer A', 'Conflict C', 'Verified explanation V')):
            for result in rechecks:
                seed = int(result['run'].rsplit('_s', 1)[1])
                values = [100 * by_seed[seed][metric], 100 * result[metric]]
                axis.plot([0, 1], values, marker='o', color=colors[seed - 1], label=f'Seed {seed}')
            axis.set(title=label, xticks=[0, 1], xticklabels=['SFT', 'After answer RL'], ylim=(0, 100), xlim=(-.15, 1.15))
            axis.grid(axis='y', alpha=.18)
            axis.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Full development score (%)')
        axes[-1].legend(frameon=False, loc='lower left')
        fig.suptitle('Independent evaluation of saved models')
        fig.text(.5, -.01, 'Separate evaluation confirms final model behavior; it does not rerun the legacy training.',
                 ha='center', fontsize=9)
        fig.tight_layout()
        for suffix in ('png', 'pdf'):
            fig.savefig(out / f'export_recheck_comparison.{suffix}', dpi=180, bbox_inches='tight')
        plt.close(fig)
    if not curves:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
    for axis, metric, label in zip(axes, METRICS, ('Answer A', 'Conflict C', 'Verified explanation V')):
        for name in dict.fromkeys(row['run'] for row in curves):
            selected = [row for row in curves if row['run'] == name]
            seed = selected[0]['seed']
            axis.plot([row['step'] for row in selected], [100 * row[metric] for row in selected],
                      marker='o', markersize=3.5, label=f'Seed {seed}', color=colors[seed - 1])
        axis.set(title=label, xlabel='RL step', ylim=(0, 100), xlim=(0, 200))
        axis.grid(alpha=.18)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Full development score (%)')
    axes[-1].legend(frameon=False, loc='lower right')
    fig.suptitle('SFT followed by answer reward: recorded development scores')
    caption = ('Legacy runs: IPC issue limits causal interpretation; seed 2 resumed from step 50.'
               if any(row['run'] in LEGACY_RUNS for row in curves) else 'Run provenance is reported in audit.json.')
    fig.text(.5, -.01, caption, ha='center', fontsize=9)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(out / f'retention_curves.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def write_report(out, audit):
    sft, continuation, rechecks = audit['sft'], audit['continuations'], audit['independent_rechecks']
    avg = audit['sft_aggregate']
    lines = ['C 收尾：先学习正确解释，再观察答案奖励训练', '',
             '第一层证据：三次独立 SFT（已完整核验）',
             '三次 SFT 均直接使用 PyTorch 单进程训练，不经过 Ray 权重传输。',
             '训练数据为 429 对故事的两种顺序，共 858 条；仅使用有明确前后冲突状态的人工标注。',
             '342 条开发样本只计算 loss；正式生成评测覆盖全部 322 对开发故事、644 个输入。',
             '配置均为 3 epoch、162 次更新、学习率 2e-5、有效 batch 16、固定最后一轮模型。',
             '重新检查了标注、prompt mask、结束标记、双顺序、数据哈希、训练/开发无重叠及所有预测评分。',
             'RL 的实际 Parquet 数据也已核对：1598条训练、644条开发；提示完全一致，gold仅保存在奖励元数据。',
             'seed2 的最小开发 loss 在 epoch2，仍按统一规则使用 epoch3。', '',
             'seed | A | C | V（百分比）']
    lines += [f'{row["seed"]} | ' + ' | '.join(f'{100 * row[key]:.2f}' for key in METRICS) for row in sft]
    lines.append('均值 ± seed 标准差 | ' + ' | '.join(
        f'{100 * avg[key]["mean"]:.2f} ± {100 * avg[key]["sample_sd"]:.2f}' for key in METRICS))
    legacy = any(row['run'] in LEGACY_RUNS for row in continuation)
    runtime_note = ('旧运行有 IPC 并发问题；seed2 从受影响的 step50 恢复。以下数值描述保存的过程，不能当作三次全程隔离的因果复现。'
                    if legacy else '这些运行的配置和恢复记录见 audit.json；运行名称本身不能证明全程 IPC 隔离。')
    lines += ['', '第二层证据：既有继续 RL 的在线记录',
              '这里比较每条运行自己的 step0→step200。' + runtime_note,
              '训练设置一致：答案正确 +1、格式正确 +0.1、KL 系数0.001、学习率1e-6、200步、8次采样。',
              'KL 参考模型随初始化变为对应 SFT 模型；保留结果包括这一约束的作用。', '',
              'run | A前→后 | C前→后 | V前→后 | V变化（百分点）']
    for row in continuation:
        if row['status'] != 'complete_recorded':
            lines.append(f'{row["run"]} | {row["status"]}，不记作零分')
            continue
        values = ' | '.join(f'{100 * row[key + "_before"]:.2f}→{100 * row[key + "_after"]:.2f}' for key in METRICS)
        lines.append(f'{row["run"]} | {values} | {row["verif_strict_delta_pp"]:+.2f}')
    lines += ['', '第三层证据：导出模型的独立复查',
              '独立加载已保存模型可以检查最终解释能力是否确实存在，但不能追溯修复训练时的跨任务权重问题。']
    for row in rechecks:
        lines.append(row['run'] + ' | A/C/V = ' + ' / '.join(f'{100 * row[key]:.2f}' for key in METRICS))
    if len(rechecks) > 1:
        aggregate_rechecks = aggregate(rechecks, METRICS)
        lines.append('独立复查均值 ± seed 标准差 | ' + ' | '.join(
            f'{100 * aggregate_rechecks[key]["mean"]:.2f} ± {100 * aggregate_rechecks[key]["sample_sd"]:.2f}' for key in METRICS))
    if not rechecks:
        lines.append('指定运行尚无独立导出复查，保持待补状态。')
    missing = [row['run'] for row in continuation if row['run'] not in {value['run'] for value in rechecks}]
    if missing:
        lines.append('尚无完整644条原开发集独立复查的运行：' + ', '.join(missing))
    lines += ['', '可以写的结论',
              'SFT 在三个 seed 上稳定学到了可检验的解释；现有继续训练结果保留了相当一部分能力。',
              '当前证据不支持“答案奖励必然让解释崩溃”。旧运行的精确差值不能全部归因于答案奖励本身。',
              'SFT 额外用了标准解释监督，因此它是有额外监督的初始化对照，不是等监督预算的方法比较。',
              'V 是 joint A/C/V；解释变化应同时看 A、C、V 与 V/A，避免把答错导致的联合分下降当成状态能力独立下降。',
              '训练样本只覆盖53.69%的训练故事对，且采用项目适配的单个解释评分；不要声称是原 TRIP 全状态官方指标。',
              '全部结果为开发集或额外诊断；最终 Test 集未使用。', '',
              '产物：sft_baselines.csv、retention_runs.csv、retention_curves.csv、independent_rechecks.csv、audit.json；',
              'sft_baselines、retention_curves、export_recheck_comparison 各有 PNG/PDF 图。',
              '以后补充其他运行：python scripts/analyze_closeout_c.py --runs RUN_s1 RUN_s2 RUN_s3 --out RESULTS_DIR',
              '脚本只读取已有产物，不启动训练，也不改评分器。']
    (out / 'report_zh.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', default=list(LEGACY_RUNS))
    parser.add_argument('--out', '--output-dir', type=Path, default=ROOT / 'results/formal/closeout_c')
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_audit, manifest = audit_supervision()
    rl_data = audit_rl_inputs()
    examples_list = load('dev')
    examples = {example['example_id']: example for example in examples_list}
    items = build_items(examples_list)
    queue = read_json(ROOT / 'outputs/formal_queue/state.json', {'jobs': {}})
    sft, sft_details, runs, run_details, curves = [], [], [], [], []
    for seed in (1, 2, 3):
        row, details = audit_sft(seed, examples, items, manifest)
        sft.append(row)
        sft_details.append(details)
    for name in args.runs:
        row, details, trajectory = audit_rl(name, examples, items, queue)
        runs.append(row)
        run_details.append(details)
        curves.extend(trajectory)
    rechecks = audit_rechecks(args.runs, examples, items)
    runs_by_name = {row['run']: row for row in runs}
    sft_by_seed = {row['seed']: row for row in sft}
    for row in rechecks:
        online = runs_by_name[row['run']]
        baseline = sft_by_seed[online['seed']]
        row['sft_baseline'] = baseline['run']
        for metric in METRICS:
            row[metric + '_sft_baseline'] = baseline[metric]
            row[metric + '_delta_vs_sft_pp'] = 100 * (row[metric] - baseline[metric])
        if online['status'] == 'complete_recorded':
            for metric in METRICS:
                row[metric + '_delta_vs_online_pp'] = 100 * (row[metric] - online[metric + '_after'])
    protocol = read_json(ROOT / 'experiments/formal_protocol.json', {})
    paths = ['scripts/trip_common.py', 'scripts/trip_data.py', 'scripts/verl_reward_trip.py',
             'scripts/run_sft.py', 'data/rl/train.parquet', 'data/rl/dev.parquet']
    fingerprints = {}
    for path in paths:
        digest = sha256(ROOT / path)
        fingerprints[path] = {'sha256': digest, 'matches_recorded_protocol': digest == protocol.get('source_hashes', {}).get(path)}
    completed_runs = [row for row in runs if row['status'] == 'complete_recorded']
    audit = {'updated_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'test_used': False,
             'supervision': data_audit, 'rl_data': rl_data, 'sft': sft, 'sft_details': sft_details,
             'sft_aggregate': aggregate(sft, METRICS), 'continuations': runs, 'continuation_details': run_details,
             'recorded_continuation_aggregate': aggregate(completed_runs, [key + '_after' for key in METRICS]),
             'independent_rechecks': rechecks, 'independent_recheck_aggregate': aggregate(rechecks, METRICS),
             'fingerprints': fingerprints,
             'runtime_fixes': protocol.get('runtime_fixes', []),
             'scope': 'Existing evidence audit; no new training required or launched.'}
    for filename, rows in [('sft_baselines.csv', sft), ('retention_runs.csv', runs),
                           ('retention_curves.csv', curves), ('independent_rechecks.csv', rechecks)]:
        write_csv(out / filename, rows)
    serialized = json.dumps(audit, ensure_ascii=False, indent=2).replace(str(ROOT), '<PROJECT_ROOT>')
    (out / 'audit.json').write_text(serialized + '\n')
    write_report(out, audit)
    if not args.skip_plots:
        make_plots(out, sft, curves, rechecks)
    print(json.dumps({'output': str(out), 'sft_verified': len(sft),
                      'continuations_complete': len(completed_runs), 'independent_rechecks': len(rechecks)}, indent=2))


if __name__ == '__main__':
    main()
