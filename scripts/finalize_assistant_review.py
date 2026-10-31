#!/usr/bin/env python3
"""Package manually written assistant judgments; never fill or edit human labels.

The input decisions must already contain a row-specific reason for every audit ID.
This script validates and summarizes those judgments; it does not generate them.
Published outputs omit the run/step mapping from the original private key.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
from pathlib import Path

from analyze_degradation import diagnose, dump_json, sha256, write_csv
from analyze_closeout_a import selected_pair_source
from trip_common import build_items
from trip_data import load

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('answer_matches_dataset', 'conflict_semantic', 'state_explains_conflict', 'format_complete')
ALLOWED = {'yes', 'no', 'uncertain'}


def keyed(rows, label):
    result = {}
    for row in rows:
        key = row['audit_id']
        if key in result:
            raise ValueError(f'Duplicate audit_id in {label}: {key}')
        result[key] = row
    return result


def validate_decisions(decisions, audit_ids):
    rows = keyed(decisions, 'manual decisions')
    if set(rows) != set(audit_ids):
        raise ValueError('Manual decisions must cover exactly the source audit IDs.')
    for audit_id, row in rows.items():
        for key in LABELS:
            if row[key] not in ALLOWED:
                raise ValueError(f'{audit_id}: invalid {key} label {row[key]!r}')
        if len(row['reason_zh'].strip()) < 15:
            raise ValueError(f'{audit_id}: a concrete row-specific review reason is required.')
        if not row['error_tags'].strip():
            raise ValueError(f'{audit_id}: error tags or correct/semantic_alternative are required.')
    return rows


def finalize(sheet, private_key, decisions_path, out):
    source_hashes = {name: sha256(path) for name, path in
                     [('human_audit_blinded.tsv', sheet), ('human_audit_private_key.json', private_key)]}
    with sheet.open(newline='') as f:
        public = keyed(csv.DictReader(f, delimiter='\t'), 'source audit')
    private = keyed(json.loads(private_key.read_text()), 'private source key')
    with decisions_path.open(newline='') as f:
        decisions = validate_decisions(list(csv.DictReader(f, delimiter='\t')), public)
    if set(public) != set(private):
        raise ValueError('Source audit and private key do not have identical IDs.')
    dev = load('dev'); byid = {x['example_id']: x for x in dev}
    items = {(x['example_id'], x['swap']): x for x in build_items(dev)}
    rows = []; json_rows = []; reviewed_at = dt.datetime.now(dt.timezone.utc).isoformat()
    for audit_id in sorted(public):
        p, k, d = public[audit_id], private[audit_id], decisions[audit_id]
        ex = byid[k['example_id']]; item = items[(k['example_id'], k['swap'])]
        original = k['automated_diagnostics']
        source_row = {'output': p['response'], 'gts': item['gold_letter'],
                      **{v: original[v] for v in ('accuracy', 'consistency', 'verif_strict', 'format_ok')}}
        diag = diagnose(k['run'], k['step'], source_row, item, ex)
        row = {'audit_id': audit_id, 'reviewer': 'assistant', 'reviewed_at_utc': reviewed_at,
               'human_review_status': 'not_performed_by_this_review',
               **{label: d[label] for label in LABELS},
               'error_tags': d['error_tags'], 'reason_zh': d['reason_zh'], 'scorer_note': d['scorer_note'],
               'project_A': diag['accuracy'], 'project_C': diag['consistency'], 'project_V': diag['verif_strict'],
               'project_F': diag['format_ok'], 'project_raw_state_match': diag['state_matches_any_gold_conflict'],
               'story_has_explicit_conflict': bool(diag['explicit_conflict']),
               'selected_pair_state_source': selected_pair_source(k['run'], p['response'], ex),
               'gold_plausible': item['gold_letter'],
               'gold_conflict_pairs_1based': json.dumps([[i+1, j+1] for i, j in ex['confl_pairs']]),
               'story_A': p['story_A'], 'story_B': p['story_B'], 'response': p['response']}
        rows.append(row)
        json_rows.append(dict(row, gold_states=ex['gold_states']))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'assistant_review.tsv', rows, delimiter='\t')
    dump_json(out / 'assistant_review.json', {
        'reviewer': 'assistant', 'review_type': 'Every row read and judged individually using story, response, and source annotations.',
        'blinding_note': 'The original sheet is method-blinded. This assistant review consulted the private source key and gold annotations for verification; it is not a fully blinded or human review. Run/step mapping is omitted from this output.',
        'source_hashes': source_hashes, 'n_rows': len(rows), 'rows': json_rows})
    counts = {label: dict(collections.Counter(r[label] for r in rows)) for label in LABELS}
    counts['error_tags'] = dict(collections.Counter(t for r in rows for t in r['error_tags'].split(';')))
    false_positive = [r['audit_id'] for r in rows if r['project_V'] and r['state_explains_conflict'] == 'no']
    semantic_not_strict = [r['audit_id'] for r in rows if not r['project_V'] and
                          all(r[label] == 'yes' for label in LABELS[:3])]
    comparisons = {
        'project_V_pass_count': sum(r['project_V'] for r in rows),
        'assistant_A_conflict_state_all_yes_count': sum(all(r[label] == 'yes' for label in LABELS[:3]) for r in rows),
        'project_V_pass_assistant_state_no': false_positive,
        'assistant_joint_yes_project_V_fail': semantic_not_strict,
        'answer_definite_disagreement': [r['audit_id'] for r in rows if r['answer_matches_dataset'] != 'uncertain'
                                        and (r['answer_matches_dataset'] == 'yes') != bool(r['project_A'])],
        'format_definite_disagreement': [r['audit_id'] for r in rows if r['format_complete'] != 'uncertain'
                                        and (r['format_complete'] == 'yes') != bool(r['project_F'])],
    }
    summary = {'reviewer': 'assistant', 'reviewed_at_utc': reviewed_at, 'n_rows': len(rows),
               'all_rows_have_individual_reasons': True, 'source_hashes': source_hashes,
               'counts': counts, 'comparisons': comparisons,
               'scope': '120 stratified pilot outputs across checkpoints and methods, including paired A/B orders; not a random population sample and not the new clean seed1 outputs.',
               'human_review': 'Pending; original human annotation sheet remains untouched.',
               'interpretation': 'Assistant semantic judgments are an audit, not human ground truth. Do not extrapolate sample proportions to the full dev set or claim inter-annotator agreement.',
               'pair_subset_caveat': 'A story can have explicit states for one conflict pair and fallback states for another; an explicit-story subset does not entirely eliminate fallback.'}
    dump_json(out / 'assistant_review_summary.json', summary)
    lines = ['120条输出的逐条 assistant 审阅',
             f'已审阅 {len(rows)}/{len(rows)} 条，每条有对应故事、模型原文、官方标注对照和具体中文理由。审核者是assistant，并未完成真人审核。',
             '原始人工审阅表及私钥映射未修改；公开产物不含完整run/step匿名映射。原表是方法盲审材料，但本次assistant审阅参考了私钥和金标，不宣称完全盲审。',
             '样本来自旧pilot的分层抽样，包含不同阶段及A/B换序；这些频数不能外推为全开发集错误率，也不是新clean seed1模型的120条语义评测。', '']
    for label in LABELS:
        lines.append(f'{label}: {counts[label]}')
    lines += ['', f"项目V通过 {comparisons['project_V_pass_count']}/120；assistant认为答案、句对、解释均成立 {comparisons['assistant_A_conflict_state_all_yes_count']}/120。这两个判定不是同一标准。",
              f"V通过但assistant认为状态不解释矛盾：{', '.join(false_positive)}。",
              f"assistant认为三项成立但V不通过：{', '.join(semantic_not_strict)}。", '',
              '评分器/标注局限的具体证据：',
              'AUDIT-026/052：剃光头后梳头，John undressed→undressed仅描述洗澡背景，fallback却给予V=1；两条是同题换序，不能算两个独立故事。',
              'AUDIT-037：扔盒子后撕盒子，box functional→functional并未解释可获得性，却V=1。该故事另有显式冲突句对，所以它也位于214对显式子集。',
              'AUDIT-020：冷茶后突然变热牛奶，milk hot→hot复制后续信息，前态未知被fallback放过；AUDIT-063的keyboard powered→powered同样没有表达关机后的限制。',
              'AUDIT-039：John hygiene的金标两端都未知，因此即使needed_by_j是长动作描述也能通过。AUDIT-050：shorts location写open/edible仍V=1，因为位置属性只核对实体和属性，不核对值。',
              'AUDIT-080：leg broken→functional与显式金标相符，但刷头发不要求腿完好，说明显式金标也可能具有错误前提。',
              'AUDIT-057：停电后烤蛋糕，oven running off→on有解释意义，但gold只接受power属性，严格V=0。这是assistant判断的语义替代表达，不把它自动改写成官方正确。',
              'AUDIT-056/065等源故事存在标签合理性问题：传真后仍可邮寄纸信；停车入库后仍可开车去商店。AUDIT-071还出现把emergency room标为broken的实体对齐错误。',
              '单句/空句对、0/0、超出故事长度，以及人名或占位字符串反复充当状态，在样本中逐条标记。F只查字段和类型，不能代替有效句号或语义检查。', '',
              '错误标签频数（可以重叠）：']
    lines.extend(f'{k}: {v}' for k, v in sorted(counts['error_tags'].items(), key=lambda kv: (-kv[1], kv[0])))
    lines += ['', '使用建议：正文将V称作“项目状态匹配通过率”，与assistant语义审阅并列报告；不因本次审阅改动原评分器或选择性修改标签。',
              '新clean三条训练的完整动态、214/108子集和真实前后例子见current/；旧三seed结果与新单seed独立复跑分别陈述。']
    (out / 'assistant_review_report_zh.txt').write_text('\n'.join(lines) + '\n')
    assert sha256(sheet) == source_hashes['human_audit_blinded.tsv'], 'Source audit changed during review packaging'
    assert sha256(private_key) == source_hashes['human_audit_private_key.json'], 'Private source key changed during review packaging'
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sheet', type=Path, default=ROOT / 'results/formal/analysis_a/human_audit_blinded.tsv')
    p.add_argument('--private-key', type=Path, default=ROOT / 'results/formal/analysis_a/human_audit_private_key.json')
    p.add_argument('--decisions', type=Path, default=ROOT / 'results/formal/closeout_a/manual_decisions.tsv')
    p.add_argument('--out', type=Path, default=ROOT / 'results/formal/closeout_a')
    args = p.parse_args()
    summary = finalize(args.sheet, args.private_key, args.decisions, args.out)
    print(json.dumps({'n_rows': summary['n_rows'], 'counts': summary['counts'], 'comparisons': summary['comparisons']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
