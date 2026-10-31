"""Refresh paper tables from saved predictions and build a separate ACL project.

The default requires all final evaluations. Use --preview while training is
running; preview builds never write a final abstract or final-results report.
This command performs no training, inference, or network publication.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def paper_sources(paper):
    return [p for p in sorted(paper.rglob('*')) if p.is_file() and
            (p.suffix in ('.tex', '.bib', '.sty', '.bst') or
             (p.suffix == '.pdf' and p.relative_to(paper).parts[0] in ('generated', 'figures')))]


def require_evaluations(root):
    """Reject partial inference summaries before producing final claims."""
    protocol_path = root / 'experiments/final_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    for model in protocol['models']:
        for split, count in (('dev', 644), ('test', 702)):
            pred = root / 'results/final/evaluations' / f"{model['run']}_full_{split}.jsonl"
            summary = json.loads(pred.with_suffix('.summary.json').read_text())
            if (summary.get('status') != 'complete' or summary.get('n') != count
                    or summary.get('complete_pair_coverage') is not True
                    or summary.get('rescoring_mismatches') != 0
                    or summary.get('predictions_sha256') != sha(pred)
                    or summary.get('evaluation_config', {}).get('protocol_sha256') != sha(protocol_path)):
                raise ValueError(f'Final evaluation has not fully verified: {pred.name}')


def final_text(root, paper):
    rows = read_csv(root / 'results/final/analysis/method_summary.csv')
    test = {r['method']: r for r in rows if r['split'] == 'test' and r['subset'] == 'all'}
    if len(test) != 6 or any(int(r['n_seeds']) != (1 if m == 'base' else 3) for m, r in test.items()):
        raise ValueError('Final prose requires all six methods and all seeds')
    def pct(method, metric='verif_strict'):
        return 100 * float(test[method][metric + '_mean'])
    a, v, s, sr = (pct(m) for m in ('answer', 'tiered', 'sft', 'sft_answer'))
    aa, va = pct('answer', 'accuracy'), pct('tiered', 'accuracy')
    abstract = (
        'Does rewarding a correct answer also produce a correct explanation? '
        'We study this question on TRIP using Qwen3.5-2B and three training seeds per condition. '
        'Our nested checks assess the plausible-story choice, conflicting sentences, and an annotation-matched physical state. '
        f'On the held-out test set, answer rewards obtain {aa:.2f}\\% choice accuracy and {a:.2f}\\% complete-check success. '
        f'Adding conflict and state rewards yields {va:.2f}\\% and {v:.2f}\\%, respectively. '
        f'After supervised explanation training, subsequent answer-reward training changes complete-check success from {s:.2f}\\% to {sr:.2f}\\%. '
        'A separate diagnostic compares wording changes, irrelevant events, and continuations that reverse the answer. '
        'Item-level review also identifies disagreements between annotation matching and semantic explanation quality. '
        'Together, these comparisons distinguish learning an explanation, retaining it, and adapting it to a changed story.'
    )
    (paper / 'generated/abstract.tex').write_text(abstract + '\n')
    conclusion = (
        f'Across three seeds on held-out TRIP stories, the complete-check scores are {a:.2f}\\% '
        f'with answer rewards and {v:.2f}\\% with the full explanation reward. '
        f'The supervised models change from {s:.2f}\\% to {sr:.2f}\\% after answer-reward continuation. '
        'These results describe the produced explanations under a fixed annotation-based scorer; '
        'the accompanying story edits and output audit identify where that score does and does not capture a useful physical explanation.'
    )
    (paper / 'generated/final_takeaways.tex').write_text(conclusion + '\n')
    labels = {'base': '初始模型', 'answer': '只奖励答案', 'conflict': '再奖励冲突',
              'tiered': '再奖励状态', 'sft': '监督学习解释', 'sft_answer': 'SFT 后继续答案奖励'}
    lines = ['## 最终重复实验与 Test 结果', '',
             '已完成修复通信隔离后的关键重复实验：三种奖励各 3 个种子，SFT 及其答案奖励继续训练各 3 个种子；另评测初始模型。', '',
             '16 个模型均完成独立开发集、最终 Test 和故事变化评测。Test 为 351 对故事、702 个双顺序输入；表中为百分比均值 ± 样本标准差。', '',
             '| 方法 | A：答案 | C：答案＋冲突 | V：完整检查 |', '|---|---:|---:|---:|']
    for method, row in test.items():
        cells = []
        for metric in ('accuracy', 'consistency', 'verif_strict'):
            mean = 100 * float(row[metric + '_mean'])
            sd = row[metric + '_sd']
            cells.append(f'{mean:.2f} ± {100*float(sd):.2f}' if sd else f'{mean:.2f}')
        lines.append('| ' + labels[method] + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', f'完整解释奖励相对答案奖励的 V 差为 **{v-a:+.2f} 个百分点**。SFT 继续训练前后 V 为 **{s:.2f}% → {sr:.2f}%**。', '',
              'V 是本项目固定评分器的通过率。旧并行通信存在问题的 RL 运行未混入此表；逐条语义审阅仍标记为助手审阅。', '',
              '论文为独立文档，proposal 保持独立。分工按小组要求保留 A–D；最终提交前由小组共同通读。', '']
    (root / 'results/final/README_section.md').write_text('\n'.join(lines))


def compile_and_package(root, paper, artifact_dir):
    tectonic = shutil.which('tectonic') or str(root / 'deliverables/tools/tectonic')
    env = os.environ.copy()
    # Reuse the project's TeX bundle; a login-shell cache can be read-only.
    env['XDG_CACHE_HOME'] = str(root / 'deliverables/tools/cache')
    subprocess.run([tectonic, '--keep-logs', '--keep-intermediates', 'main.tex'], cwd=paper, env=env, check=True)
    log = (paper / 'main.log').read_text(errors='replace')
    if re.search(r'Overfull \\[hv]box|There were undefined references|Citation .* undefined', log):
        raise ValueError('Paper has an overflow or unresolved reference; inspect main.log')
    aux = (paper / 'main.aux').read_text()
    match = re.search(r'\\newlabel\{page:first-references\}\{\{[^}]*\}\{(\d+)\}', aux)
    if not match:
        raise ValueError('Cannot locate the first references page')
    # The clearpage before this label flushes every main-text figure/table.
    pages = int(match[1]) - 1
    if pages > 11:
        raise ValueError(f'Main text uses {pages} pages; course limit is 11')
    artifact_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(paper / 'main.pdf', artifact_dir / 'CSE595_Group2_FinalPaper_Draft.pdf')
    package = artifact_dir / 'CSE595_Group2_FinalPaper_Overleaf.zip'
    with zipfile.ZipFile(package, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paper_sources(paper):
            archive.write(path, path.relative_to(paper))
    return pages, package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--skip-analysis', action='store_true', help='Package the already generated manuscript only.')
    parser.add_argument('--no-compile', action='store_true')
    args = parser.parse_args()
    if args.no_compile and not args.preview:
        parser.error('A final build must compile and check the PDF; --no-compile is preview-only')
    paper = ROOT / 'final_paper'
    result = ROOT / 'results/final'
    result.mkdir(parents=True, exist_ok=True)
    atomic_json(result / 'paper_build.json', dict(status='building', started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    if args.preview:
        for name in ('abstract.tex', 'final_takeaways.tex'):
            (paper / 'generated' / name).unlink(missing_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'outputs/final_queue/matplotlib'))
    if not args.preview:
        require_evaluations(ROOT)
    if not args.skip_analysis:
        commands = [
            ['analyze_final_results.py', '--splits', 'dev'] + (['--allow-incomplete'] if args.preview else ['test']),
            ['analyze_clean_retention.py'] + ([] if args.preview else ['--include-test', '--require-complete']),
            ['analyze_final_challenge.py'] + ([] if args.preview else ['--require-complete']),
        ]
        for command in commands:
            subprocess.run([sys.executable, str(ROOT / 'scripts' / command[0]), *command[1:]], cwd=ROOT, check=True)
    elif not args.preview:
        raise ValueError('--skip-analysis is allowed only for packaging a preview')
    for path in (result / 'analysis').iterdir():
        if path.suffix in ('.tex', '.pdf'):
            shutil.copy2(path, paper / 'generated' / path.name)
    for name, folder in (('c_retention_results.tex', 'tables'), ('c_retention_dev.pdf', 'figures')):
        source = result / 'c_retention' / name
        if source.exists():
            shutil.copy2(source, paper / folder / name)
    if not args.preview:
        final_text(ROOT, paper)
    pages, package = (None, None) if args.no_compile else compile_and_package(ROOT, paper, ROOT / 'deliverables/final_paper')
    marker = dict(status='draft_partial_results' if args.preview else 'results_complete_manuscript_draft',
                  built_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), main_text_pages=pages,
                  source_zip=str(package) if package else None, proposal_modified=False,
                  submitted=False, individual_role_mapping_confirmed=False,
                  contribution_policy='A-D work packages retained at the group request')
    if package:
        marker.update(pdf_sha256=sha(paper / 'main.pdf'), zip_sha256=sha(package),
                      source_files={str(p.relative_to(paper)): sha(p) for p in paper_sources(paper)})
    atomic_json(result / 'paper_build.json', marker)
    print(json.dumps({k: marker[k] for k in ('status', 'main_text_pages', 'source_zip')}))


if __name__ == '__main__':
    main()
