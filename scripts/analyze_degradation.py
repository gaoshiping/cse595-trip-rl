#!/usr/bin/env python3
"""Recompute explanation-degradation diagnostics from saved TRIP dev outputs.

No training and no test-set evaluation. Run after sourcing scripts/env.sh.
The gold label, prompt text and saved reward metrics are cross-checked for every
row, so reports do not depend on an assumed order of examples in the JSONL.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trip_common import (build_items, entity_match, extract_json, normalize_rf,
                         norm_value, score, split_thinking, state_match,
                         well_formed, well_formed_rf)
from trip_data import ADJ, ORIG, load

ROOT = Path(__file__).resolve().parents[1]
PILOT_RUNS = [
    'grpo_answer_s1', 'grpo_answer_s2', 'grpo_answer_s3',
    'grpo_answer_kl_s2', 'grpo_answer_kl_s3', 'grpo_tiered_s1',
    'grpo_rf_answer_s1', 'grpo_rf_answer_s2', 'grpo_rf_answer_s3',
    'grpo_rf_locate_s1', 'grpo_rf_locate_s2', 'grpo_rf_locate_s3',
    'grpo_answer_nofmt_s1', 'grpo_answer_nofmt_s2', 'grpo_answer_nofmt_s3',
]
LADDER = ['parse_fail', 'wrong_answer', 'wrong_conflict', 'wrong_state', 'fully_correct']
STATE_ERRORS = ['missing_state', 'wrong_attribute', 'wrong_entity_for_attribute', 'wrong_values', 'matched']


def dump_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def write_completion(out, summaries, output_count, checkpoint_count):
    """Publish an atomic marker only after every analysis artifact is ready."""
    run_max_steps = {}
    for row in summaries:
        run_max_steps[row['run']] = max(run_max_steps.get(row['run'], -1), int(row['step']))
    marker = {
        'status': 'complete',
        'completed_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'run_ids': sorted(run_max_steps),
        'run_max_steps': dict(sorted(run_max_steps.items())),
        'output_count': output_count,
        'checkpoint_count': checkpoint_count,
    }
    path = out / 'completion.json'
    temp = path.with_suffix('.json.tmp')
    dump_json(temp, marker)
    temp.replace(path)


def write_csv(path, rows, delimiter=','):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(text):
    start = text.index('Story A:')
    end = text.index('\n\nOne of the two stories', start)
    return text[start:end].strip()


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def flatten(d, prefix=''):
    result = {}
    for k, v in d.items():
        key = f'{prefix}.{k}' if prefix else k
        if isinstance(v, dict):
            result.update(flatten(v, key))
        else:
            result[key] = v
    return result


def config_audit(out):
    runs = ['grpo_answer_kl_s2', 'grpo_answer_kl_s3']
    missing = [r for r in runs if not (ROOT / 'outputs' / r / 'hydra/.hydra/config.yaml').is_file()]
    if missing:
        audit = {'status': 'not_available', 'runs': runs, 'missing_configs': missing,
                 'note': 'Historical baseline configs are optional and are not distributed with the code.'}
        dump_json(out/'baseline_reuse_audit.json', audit)
        return audit
    configs = {}
    hashes = {}
    for run in runs:
        p = ROOT / 'outputs' / run / 'hydra/.hydra/config.yaml'
        configs[run] = flatten(yaml.safe_load(p.read_text()))
        hashes[run] = sha256(p)
    diff = {k: [configs[r].get(k) for r in runs] for k in sorted(set().union(*configs.values()))
            if configs[runs[0]].get(k) != configs[runs[1]].get(k)}
    allowed = {'data.seed', 'actor_rollout_ref.rollout.seed',
               'ray_kwargs.ray_init._temp_dir', 'trainer.default_local_dir',
               'trainer.experiment_name', 'trainer.rollout_data_dir', 'trainer.validation_data_dir'}
    assert set(diff) <= allowed, diff
    keys = ['actor_rollout_ref.model.path', 'data.train_files', 'data.val_files',
            'data.train_batch_size', 'actor_rollout_ref.actor.optim.lr',
            'actor_rollout_ref.actor.ppo_mini_batch_size', 'actor_rollout_ref.actor.use_kl_loss',
            'actor_rollout_ref.actor.kl_loss_coef', 'actor_rollout_ref.actor.kl_loss_type',
            'actor_rollout_ref.actor.fsdp_config.param_offload',
            'actor_rollout_ref.actor.fsdp_config.optimizer_offload',
            'actor_rollout_ref.rollout.n', 'actor_rollout_ref.rollout.temperature',
            'actor_rollout_ref.rollout.val_kwargs.do_sample', 'trainer.n_gpus_per_node',
            'trainer.total_training_steps', 'reward.custom_reward_function.reward_kwargs.mode']
    audit = {'status': 'checked', 'runs': runs, 'config_sha256': hashes, 'differences': diff,
             'same_setup_except_seeds_and_paths': True,
             'shared_configuration': {k: configs[runs[0]].get(k) for k in keys},
             'current_data_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in
                                     [ROOT/'data/rl/train.parquet', ROOT/'data/rl/dev.parquet'] if p.is_file()},
             'checkpoint_exists': {r: (ROOT/'checkpoints'/r/'hf_step200').exists() for r in runs},
             'reuse_note': 'Configs match; match the frozen protocol to these runs. Both offload flags are false. Current data hashes are recorded now, not historical training-time hashes.'}
    dump_json(out/'baseline_reuse_audit.json', audit)
    return audit


def selected_golds(ex):
    return [g for entry in ex['gold_states'].values() for g in (entry['contra'] or entry['nondefault'])]


def state_error(pred, golds):
    if not isinstance(pred, dict):
        return 'missing_state'
    att = str(pred.get('attribute', '')).strip().lower()
    by_att = [g for g in golds if g['attribute'] == att]
    if not by_att:
        return 'wrong_attribute'
    by_entity = [g for g in by_att if entity_match(pred.get('entity'), g['entity'])]
    if not by_entity:
        return 'wrong_entity_for_attribute'
    return 'matched' if state_match(pred, by_entity, strict=True) else 'wrong_values'


def diagnose(run, step, row, item, ex):
    rf = run.startswith('grpo_rf_')
    raw = extract_json(split_thinking(row['output'])[1])
    pred = normalize_rf(raw) if rf else raw
    m = score(item, ex, pred)
    f = int(well_formed_rf(raw) if rf else well_formed(raw))
    for key in ('accuracy', 'consistency', 'verif_strict'):
        assert int(row[key]) == m[key], (run, step, item['example_id'], key)
    assert int(row['format_ok']) == f, (run, step, item['example_id'], 'format')
    assert row['gts'] == item['gold_letter']
    state = pred.get('state') if isinstance(pred, dict) else None
    conflict = pred.get('conflict') if isinstance(pred, dict) else None
    # Reproduce score() coercion exactly; invalid *format* is tracked separately.
    # The legacy scorer can accept an indexable value such as "23" as [2, 3].
    try:
        pair = tuple(int(conflict[k]) - 1 for k in (0, 1))
    except (ValueError, TypeError, KeyError, IndexError):
        pair = None
    bounds = len(ex['stories'][1-ex['label']])
    numeric = isinstance(conflict, list) and len(conflict) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in conflict)
    out_of_bounds = bool(numeric and any(x < 1 or x > bounds for x in conflict))
    same_index = bool(numeric and conflict[0] == conflict[1])
    reverse_index = bool(numeric and conflict[0] > conflict[1])
    pair_right = bool(pair in ex['confl_pairs'])
    raw_state = int(state_match(state, selected_golds(ex), strict=True))
    conditional_state_error = ''
    if m['consistency']:
        g = ex['gold_states'][f'{pair[0]}-{pair[1]}']
        conditional_state_error = state_error(state, g['contra'] or g['nondefault'])
    if pred is None:
        ladder = 'parse_fail'
    elif not m['accuracy']:
        ladder = 'wrong_answer'
    elif not m['consistency']:
        ladder = 'wrong_conflict'
    elif not m['verif_strict']:
        ladder = 'wrong_state'
    else:
        ladder = 'fully_correct'
    att = str(state.get('attribute', '')).strip().lower() if isinstance(state, dict) else ''
    entity = str(state.get('entity', '')).strip().lower() if isinstance(state, dict) else ''
    state_sig = json.dumps(state, ensure_ascii=False, sort_keys=True) if isinstance(state, dict) else '<missing>'
    explanation_sig = json.dumps({'conflict': conflict, 'state': state}, ensure_ascii=False, sort_keys=True) if pred else '<unparsed>'
    explicit = any(g['contra'] for g in ex['gold_states'].values())
    return dict(run=run, step=step, example_id=item['example_id'], swap=item['swap'],
                explicit_conflict=int(explicit), accuracy=m['accuracy'], consistency=m['consistency'],
                verif_strict=m['verif_strict'], format_ok=f, parsed=int(pred is not None),
                raw_conflict_pair_correct=int(pair_right), state_matches_any_gold_conflict=raw_state,
                empty_conflict=int(conflict == []), invalid_conflict_shape=int(not numeric),
                out_of_bounds_indices=int(out_of_bounds), equal_indices=int(same_index),
                reversed_indices=int(reverse_index), error_stage=ladder,
                state_error_given_correct_answer_conflict=conditional_state_error,
                predicted_choice=str(pred.get('plausible', '')) if pred else '',
                predicted_attribute=att, predicted_entity=entity,
                state_template=state_sig, explanation_template=explanation_sig,
                response_chars=len(row['output']))


def aggregate(rows, subset='all'):
    n = len(rows)
    first = rows[0]
    result = dict(run=first['run'], step=first['step'], subset=subset, n_inputs=n,
                  n_story_pairs=len({r['example_id'] for r in rows}))
    for key in ('accuracy', 'consistency', 'verif_strict', 'format_ok', 'parsed',
                'raw_conflict_pair_correct', 'state_matches_any_gold_conflict', 'empty_conflict',
                'invalid_conflict_shape', 'out_of_bounds_indices', 'equal_indices', 'reversed_indices', 'response_chars'):
        result[key] = sum(r[key] for r in rows) / n
    num_c = sum(r['consistency'] for r in rows)
    result['state_pass_given_correct_answer_conflict'] = sum(r['verif_strict'] for r in rows) / num_c if num_c else None
    result['conditional_state_denominator'] = num_c
    for stage in LADDER:
        result[f'count_{stage}'] = sum(r['error_stage'] == stage for r in rows)
    for err in STATE_ERRORS:
        result[f'count_state_{err}_given_C'] = sum(r['state_error_given_correct_answer_conflict'] == err for r in rows)
    for field in ('predicted_attribute', 'state_template', 'explanation_template'):
        cnt = collections.Counter(r[field] for r in rows)
        top, count = cnt.most_common(1)[0]
        result[f'{field}_top1'] = top
        result[f'{field}_top1_share'] = count / n
        result[f'{field}_unique_count'] = len(cnt)
    pairs = collections.defaultdict(list)
    for r in rows:
        pairs[r['example_id']].append(r)
    assert all(len(v) == 2 for v in pairs.values())
    result['both_orders_correct_accuracy'] = sum(all(r['accuracy'] for r in v) for v in pairs.values()) / len(pairs)
    result['both_orders_correct_verif'] = sum(all(r['verif_strict'] for r in v) for v in pairs.values()) / len(pairs)
    result['pred_A_fraction'] = sum(r['predicted_choice'] == 'A' for r in rows) / n
    assert sum(result[f'count_{x}'] for x in LADDER) == n
    return result


def bootstrap_final(rows, rng, n_resamples=2000):
    grouped = collections.defaultdict(list)
    for r in rows:
        grouped[r['example_id']].append(r)
    pairs = sorted(grouped)
    means = np.asarray([[np.mean([r[k] for r in grouped[p]]) for k in ('accuracy', 'consistency', 'verif_strict')]
                        for p in pairs])
    draws = rng.integers(0, len(pairs), (n_resamples, len(pairs)))
    values = means[draws].mean(axis=1)
    cis = np.quantile(values, [.025, .975], axis=0)
    return {f'{key}_{bound}': float(cis[i, j]) for j, key in enumerate(('accuracy', 'consistency', 'verif_strict'))
            for i, bound in enumerate(('ci_low', 'ci_high'))}


def plots(out, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    allrows = [r for r in summaries if r['subset'] == 'all']
    run_order = list(dict.fromkeys(r['run'] for r in allrows))
    colors = {'accuracy': '#2861d7', 'consistency': '#d98231', 'verif_strict': '#078575', 'format_ok': '#8b6d9c'}
    labels = {'accuracy': 'Correct choice', 'consistency': 'Choice + conflicts', 'verif_strict': 'Choice + full explanation', 'format_ok': 'Complete format'}
    nrows = math.ceil(len(run_order) / 3)
    fig, axes = plt.subplots(nrows, 3, figsize=(14, 3.2*nrows), sharex=True, sharey=True, squeeze=False)
    for ax, run in zip(axes.flat, run_order):
        rr = [r for r in allrows if r['run'] == run]
        for key in colors:
            ax.plot([r['step'] for r in rr], [100*r[key] for r in rr], label=labels[key], color=colors[key], lw=1.7)
        ax.set_title(run.replace('grpo_', ''), fontsize=10)
        ax.set_ylim(-2, 102); ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(run_order):]: ax.set_visible(False)
    for ax in axes[:, 0]: ax.set_ylabel('Percent of all dev inputs')
    for ax in axes[-1]: ax.set_xlabel('Training step')
    handles, legend_labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0,0,1,.97))
    for suffix in ('.png','.pdf'): fig.savefig(out/f'all_pilot_learning_curves{suffix}', dpi=180)
    plt.close(fig)
    preferred = ['grpo_answer_kl_s2', 'grpo_answer_kl_s3', 'grpo_tiered_s1']
    runs = [r for r in preferred if r in run_order] or run_order[:3]
    fig, grid = plt.subplots(1, len(runs), figsize=(4*len(runs), 3.7), sharey=True, squeeze=False)
    axes = grid[0]
    for ax, run in zip(axes, runs):
        rr=[r for r in allrows if r['run']==run]
        for key in ('accuracy','verif_strict','format_ok'):
            ax.plot([r['step'] for r in rr],[100*r[key] for r in rr],color=colors[key],label=labels[key],lw=2)
        ax.set_title(run.replace('grpo_',''));ax.set_xlabel('Training step');ax.set_ylim(-2,102);ax.grid(alpha=.2)
    axes[0].set_ylabel('Percent of all dev inputs')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.9))
    for suffix in ('.png','.pdf'):fig.savefig(out/f'main_pilot_dynamics{suffix}',dpi=180)
    plt.close(fig)
    finals=[r for r in allrows if r['step']==200]
    if not finals:
        for suffix in ('.png','.pdf'):
            (out/f'final_error_breakdown{suffix}').unlink(missing_ok=True)
        return  # Do not label an intermediate checkpoint as a final result.
    fig,ax=plt.subplots(figsize=(11,max(7,.4*len(finals)+1)))
    left=np.zeros(len(finals));cs=['#9e9e9e','#d65345','#d98231','#8b6d9c','#078575']
    for stage,c in zip(LADDER,cs):
        vals=np.array([100*r[f'count_{stage}']/r['n_inputs'] for r in finals])
        ax.barh(range(len(finals)),vals,left=left,color=c,label=stage.replace('_',' '));left+=vals
    ax.set_yticks(range(len(finals)),[r['run'].replace('grpo_','') for r in finals]);ax.invert_yaxis()
    ax.set_xlabel('Percent of all dev inputs at step 200');ax.set_xlim(0,100)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=3,frameon=False)
    fig.tight_layout()
    for suffix in ('.png','.pdf'):fig.savefig(out/f'final_error_breakdown{suffix}',dpi=180)
    plt.close(fig)


def audit_pair_info(out):
    """Check the public/private identity mapping without changing human labels."""
    public_path = out / 'human_audit_blinded.tsv'
    private_path = out / 'human_audit_private_key.json'
    present = [public_path.exists(), private_path.exists()]
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f'Incomplete human audit pair in {out}; preserve and restore the missing counterpart')
    with public_path.open(newline='') as handle:
        public = list(csv.DictReader(handle, delimiter='\t'))
    private = json.loads(private_path.read_text())
    public_ids = [r['audit_id'] for r in public]
    private_ids = [r['audit_id'] for r in private]
    if not public_ids or len(set(public_ids)) != len(public_ids) or sorted(public_ids) != sorted(private_ids):
        raise ValueError(f'Human audit TSV/private-key identities differ in {out}; neither file was changed')
    return {'directory': str(out), 'samples': len(public_ids)}


def audit_sample(out, records, dev_by_id, rng, regenerate=False):
    existing = audit_pair_info(out)
    if existing is not None and not regenerate:
        return {**existing, 'action': 'preserved'}
    # Explicit regeneration publishes a NEW directory, never replacing the
    # original sheet or its private mapping, even if annotations are empty.
    if regenerate:
        versions = out / 'audit_versions'
        versions.mkdir(exist_ok=True)
        name = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        destination = versions / name
        with tempfile.TemporaryDirectory(prefix='.building_', dir=versions) as temp:
            info = audit_sample(Path(temp), records, dev_by_id, rng)
            Path(temp).rename(destination)
        return {**info, 'directory': str(destination), 'action': 'regenerated_new_version'}
    # With the original 15 complete pilots this remains 15*(2+3+3)=120.
    # Other inputs use their available first/middle/last checkpoints.
    chosen=[]
    for run in dict.fromkeys(r['run'] for r in records):
        steps=sorted({r['step'] for r in records if r['run']==run})
        stages_to_sample=dict([(steps[0],2),(steps[len(steps)//2],3),(steps[-1],3)])
        for step,n in stages_to_sample.items():
            pool=[r for r in records if r['run']==run and r['step']==step]
            n=min(n,len({r['example_id'] for r in pool}))
            buckets=collections.defaultdict(list)
            for r in pool:buckets[r['diag']['error_stage']].append(r)
            for bucket in buckets.values():rng.shuffle(bucket)
            stages=list(buckets);rng.shuffle(stages)
            selected=[];used=set()
            while len(selected)<n:
                for stage in stages:
                    while buckets[stage] and buckets[stage][-1]['example_id'] in used:buckets[stage].pop()
                    if buckets[stage]:
                        r=buckets[stage].pop();selected.append(r);used.add(r['example_id'])
                        if len(selected)==n:break
            chosen.extend(selected)
    rng.shuffle(chosen)
    public=[];private=[]
    for i,r in enumerate(chosen,1):
        aid=f'AUDIT-{i:03d}';ex=dev_by_id[r['example_id']];order=[0,1] if r['swap']==0 else [1,0]
        story=lambda idx:'\n'.join(f'{j+1}. {t}' for j,t in enumerate(ex['stories'][idx]))
        public.append(dict(audit_id=aid,story_A=story(order[0]),story_B=story(order[1]),response=r['output'],
                           answer_correct='',conflict_correct='',state_semantically_correct='',
                           format_complete='',error_tags='',annotator='',review_notes=''))
        private.append(dict(audit_id=aid,run=r['run'],step=r['step'],example_id=r['example_id'],swap=r['swap'],
                            automated_diagnostics=r['diag']))
    if not public:
        return {'directory':str(out),'samples':0,'action':'no_available_outputs'}
    write_csv(out/'human_audit_blinded.tsv',public,delimiter='\t')
    dump_json(out/'human_audit_private_key.json',private)
    (out/'human_audit_instructions.txt').write_text(
        f'人工复核任务：{len(public)} 条，方法名称和训练阶段已隐藏。\n'
        '当前尚未进行人工标注；空白字段是有意保留，不能视作人工审计结果。\n'
        '每条根据故事和响应填写 answer_correct、conflict_correct、state_semantically_correct、format_complete：yes/no/uncertain。\n'
        'state_semantically_correct 要检查实体、属性、先前状态、后续动作所需状态；不要仅依据输出是否匹配固定用词。\n'
        'error_tags 可多选 missing/invalid_index/wrong_entity/wrong_attribute/wrong_value/irrelevant/template/other，并说明理由。\n'
        '原始结构保留，个别格式可能提示实验类别；隐藏方法名称不等于完全无法推测来源。\n'
        '样本按运行、已有首/中/末验证点和自动错误类别分层选取，不能将人工样本错误率直接当作总体错误率。\n'
        '建议第二位成员独立复核至少 30 条，再讨论分歧。全部输入均来自开发集，没有使用 Test。\n')
    return {**audit_pair_info(out), 'action': 'created'}


def examples(out, records, dev_by_id):
    bykey={(r['run'],r['step'],r['example_id'],r['swap']):r for r in records}
    candidates=[]
    for run in dict.fromkeys(r['run'] for r in records):
        steps=sorted({r['step'] for r in records if r['run']==run})
        if len(steps)<2:
            continue
        base={r['example_id']:r for r in records if r['run']==run and r['step']==steps[0] and r['swap']==0}
        for eid,early in sorted(base.items()):
            late=bykey.get((run,steps[-1],eid,0))
            if late and early['diag']['verif_strict'] and not late['diag']['verif_strict'] and late['diag']['accuracy']:
                candidates.append((run,eid,[steps[0],steps[len(steps)//2],steps[-1]]))
    cases=[];text=['训练前后真实输出示例（按规则选取，不代表总体分布）','',
                    '选择规则：按所选运行及 example_id 顺序，选出最早完整验证点 V=1、最新完整验证点 A=1 且 V=0 的前五个样本，展示已有首/中/末输出。','']
    for run,eid,steps in candidates[:5]:
        ex=dev_by_id[eid];case={'run':run,'example_id':eid,'stories':ex['stories'],'gold_plausible':'AB'[ex['label']],
                              'gold_conflicts_1based':[[i+1,j+1] for i,j in ex['confl_pairs']], 'gold_states':ex['gold_states'],'outputs':[]}
        text.extend([f'样本 {eid}',f'合理故事：{case["gold_plausible"]}；冲突句：{case["gold_conflicts_1based"]}'])
        for idx,story in enumerate(ex['stories']):
            text.append(f'Story {"AB"[idx]}');text.extend(f'{j+1}. {s}' for j,s in enumerate(story))
        for step in dict.fromkeys(steps):
            r=bykey[(run,step,eid,0)]
            case['outputs'].append({'run':run,'step':step,'output':r['output'],'accuracy':r['diag']['accuracy'],
                                    'consistency':r['diag']['consistency'],'verif_strict':r['diag']['verif_strict']})
            text.extend([f'{run} step {step} (A/C/V={r["diag"]["accuracy"]}/{r["diag"]["consistency"]}/{r["diag"]["verif_strict"]})',r['output']])
        cases.append(case);text.append('')
    if not cases:
        text.append('当前所选输出没有符合上述条件的前后案例；未生成示例，不表示整体不存在退化。')
    dump_json(out/'before_after_examples.json',cases)
    (out/'before_after_examples.txt').write_text('\n'.join(text)+'\n')


def report(out, summaries, manifest):
    finals={r['run']:r for r in summaries if r['subset']=='all' and r['step']==200}
    run_order=list(dict.fromkeys(r['run'] for r in summaries))
    fmt=lambda v:f'{100*v:.1f}%'
    lines=['A 任务：已有训练输出的解释退化分析','',
           f'已重算 {len(run_order)} 条运行的 {len(manifest)} 个验证文件，每个文件 644 个输入（322 个故事对 x 两种顺序）。',
           f'总计 {sum(m["n_rows"] for m in manifest):,} 条输出。每条均按故事文本映射到原始开发样本，并核对正确选项、A/C/V 和格式分与保存日志一致。',
           '本报告没有启动训练，没有评测最终 Test；人工标注状态请查看复核表。','',
           '1. 最终结果（A=答案；C=答案+冲突；V=答案+冲突+状态；F=字段结构）']
    for run in run_order:
        if run not in finals:
            last=max(r['step'] for r in summaries if r['run']==run)
            lines.append(f'{run}: 尚无完整 step200 验证；目前最新完整验证为 step{last}。')
            continue
        r=finals[run]
        lines.append(f'{run}: A {fmt(r["accuracy"])} / C {fmt(r["consistency"])} / V {fmt(r["verif_strict"])} / F {fmt(r["format_ok"])}；越界句子编号 {fmt(r["out_of_bounds_indices"])}；同一句两次 {fmt(r["equal_indices"])}')
    lines.extend(['','2. 直接可见的退化现象'])
    for run in run_order:
        rr=[r for r in summaries if r['run']==run and r['subset']=='all']
        peak=max(rr,key=lambda r:r['verif_strict']);last=max(rr,key=lambda r:r['step'])
        lines.append(f'{run}: V 的保存验证点峰值为第 {peak["step"]} 步 {fmt(peak["verif_strict"])}，最新第 {last["step"]} 步为 {fmt(last["verif_strict"])}；该验证点最高频属性为 {last["predicted_attribute_top1"]!r}，占全部输入 {fmt(last["predicted_attribute_top1_share"])}。')
    lines.extend(['','3. 区分“完整解释失败”和“状态本身失败”',
                  'final_summary.csv 同时包含联合 V、独立于答案/预测冲突的 state_matches_any_gold_conflict，以及答案和冲突都正确条件下的状态通过率 V/C。',
                  '独立状态匹配仅表示状态字段匹配某个金标准冲突的状态，不能据此说整条解释正确。V/C 的分母在 conditional_state_denominator 中；分母为零时留空。',
                  '最终错误分解按 parse_fail > wrong_answer > wrong_conflict > wrong_state > fully_correct 分层，每条恰好一类；它不等于模型内部失败原因。',
                  '实体/属性/状态值错误只在答案和冲突均正确的输出上细分，因此不会把所有 V 失败都归为物理状态错误。','',
                  '4. 子集与模板统计',
                  '同时报告全量 322 对、具有明确矛盾状态的 214 对，以及其余 108 对回退标注子集。所有比例以该行 n_inputs 为分母。',
                  '模板集中度使用当前输出状态字段或完整解释字段的精确 JSON 重复率，不能把重复率本身等同于错误。缺失状态和未解析输出作为单独类别保留。',
                  '沿用原评分器的整数转换规则：个别中间输出虽不是规范两元素列表，仍可能被解释为正确句子编号。结构错误另计；不能把 C 或 V 自动等同于格式通过。',
                  '样本置信区间使用故事对 bootstrap，两种顺序绑定抽样；它不包含训练随机性。不同重复运行的差异另行展示。','',
                  '5. 正式基线复用',
                  'baseline_reuse_audit.json 记录两条历史基线配置是否可用；缺失历史配置不影响所选运行的评分。',
                  '复用核对仅针对配置实际存在的历史运行，不能代替对自己训练设置的记录。数据哈希在分析时记录。','',
                  '6. 人工复核与案例',
                  'human_audit_blinded.tsv 的样本数随可用运行和验证点变化；对应方法与训练阶段在 private_key 文件中保存。已有样本、映射与标签始终保留。',
                  f'before_after_examples.txt 展示 {len(json.loads((out/"before_after_examples.json").read_text()))} 个符合公开筛选规则的前后案例。','',
                  '7. 如何解释结果',
                  '比较同一运行不同验证点的 A/C/V，再结合越界编号、属性集中度和错误类型定位解释变化。',
                  '运行间比较需匹配训练设置并报告不同随机种子；中间验证点不能当作第 200 步最终结果。'])
    (out/'results_report_zh.txt').write_text('\n'.join(lines)+'\n')


def select_runs(root, requested=None, extra=()):
    """Resolve run names/globs without requiring private historical outputs."""
    selected=[];missing=[]
    patterns=list(PILOT_RUNS if requested is None else requested)+list(extra)
    for pattern in patterns:
        if '/' in pattern or '\\' in pattern or pattern in ('.','..'):
            raise ValueError('Run names/patterns must refer to direct directories under outputs/.')
        matches=[p.name for p in sorted((root/'outputs').glob(pattern)) if p.is_dir() and (p/'val').is_dir()]
        if not matches:
            if requested is not None or pattern in extra:
                raise ValueError(f'No outputs/{pattern}/val directory matched; supply a saved run with --runs.')
            missing.append(pattern)
        selected.extend(name for name in matches if name not in selected)
    if not selected:
        raise ValueError('No saved validation outputs found. Historical model outputs are not included in Git. '
                         'Place your run under outputs/<run>/val/ and use --runs <run>; see docs/A_ANALYSIS.md.')
    return selected,missing


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/formal/analysis_a')
    parser.add_argument('--runs',nargs='+',help='Analyze only these output directory names or quoted glob patterns, e.g. "formal_*". Default: available historical pilots.')
    parser.add_argument('--extra-runs',nargs='*',default=[],help='Add these output directory names/globs to the selected runs; missing historical pilots are skipped.')
    parser.add_argument('--regenerate-audit',action='store_true',help='Create a timestamped audit_versions subdirectory; never overwrite the original human audit TSV/private-key pair.')
    args=parser.parse_args()
    try:
        runs,missing=select_runs(ROOT,args.runs,args.extra_runs)
    except ValueError as exc:
        parser.error(str(exc))
    if missing:
        print(f'Skipping {len(missing)} unavailable historical runs (raw outputs are not distributed in Git): '+', '.join(missing),file=sys.stderr)
    if not Path(ORIG).is_file():
        parser.error('TRIP source data is missing. Run python scripts/download_data.py first; see docs/DATA.md.')
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    dev=load('dev');byid={d['example_id']:d for d in dev};items=build_items(dev)
    lookup={fingerprint(item['prompt']):item for item in items}
    assert len(dev)==322 and len(lookup)==644
    assert sum(any(g['contra'] for g in d['gold_states'].values()) for d in dev)==214
    config_audit(out)
    all_diags=[];summaries=[];finals=[];records=[];manifest=[];rng=np.random.default_rng(595)
    skipped=[]
    for run in runs:
        files=sorted((ROOT/'outputs'/run/'val').glob('*.jsonl'),key=lambda p:int(p.stem))
        for path in files:
            step=int(path.stem)
            try:
                rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
            except json.JSONDecodeError:
                skipped.append({'path':str(path.relative_to(ROOT)),'reason':'incomplete JSONL'});continue
            if len(rows)!=644:
                skipped.append({'path':str(path.relative_to(ROOT)),'reason':f'{len(rows)} rows, expected 644'});continue
            diags=[];seen=set()
            for row in rows:
                item=lookup[fingerprint(row['input'])];key=(item['example_id'],item['swap']);assert key not in seen;seen.add(key)
                diag=diagnose(run,step,row,item,byid[item['example_id']]);diags.append(diag)
                records.append(dict(run=run,step=step,example_id=item['example_id'],swap=item['swap'],output=row['output'],diag=diag))
            all_diags.extend(diags)
            for subset,subrows in [('all',diags),('explicit_conflict',[r for r in diags if r['explicit_conflict']]),('fallback',[r for r in diags if not r['explicit_conflict']])]:
                summary=aggregate(subrows,subset);summaries.append(summary)
                if step==200:
                    final=dict(summary);final.update(bootstrap_final(subrows,rng));finals.append(final)
            manifest.append({'path':str(path.relative_to(ROOT)),'sha256':sha256(path),'n_rows':len(rows)})
        print(f'Analyzed {run}',flush=True)
    if not summaries:
        parser.error('Selected runs contain no complete 644-input development checkpoint. Wait for validation to finish; see docs/A_ANALYSIS.md.')
    write_csv(out/'learning_curves.csv',summaries)
    write_csv(out/'final_summary.csv',finals)
    if not finals:
        (out/'final_summary.csv').write_text('run,step,subset,n_inputs,accuracy,consistency,verif_strict\n')
    write_csv(out/'per_output_diagnostics.csv.gz',all_diags)
    dump_json(out/'provenance.json',{'input_files':manifest,'dev_pair_count':322,'evaluated_input_count_per_checkpoint':644,
                                    'validation_checkpoints':len(manifest),'outputs_recomputed':len(all_diags),
                                    'requested_runs':runs,'missing_historical_runs':missing,'skipped_incomplete_files':skipped,
                                    'test_evaluated':False,'human_audit_completed':False,'scorer_sha256':sha256(ROOT/'scripts/trip_common.py'),
                                    'data_loader_sha256':sha256(ROOT/'scripts/trip_data.py'),'analysis_script_sha256':sha256(Path(__file__))})
    audit_info=audit_sample(out,records,byid,random.Random(595),regenerate=args.regenerate_audit)
    examples(out,records,byid);plots(out,summaries);report(out,summaries,manifest)
    write_completion(out,summaries,len(all_diags),len(manifest))
    print(json.dumps({'out':str(out),'runs':len(set(r['run'] for r in summaries)),'checkpoints':len(manifest),'rows':len(all_diags),'human_audit':audit_info},ensure_ascii=False))


if __name__=='__main__':main()
