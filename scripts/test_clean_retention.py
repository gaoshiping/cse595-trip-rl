"""CPU checks for the final C pairing, provenance, and held-out-data boundary."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_clean_retention as analysis


class CleanRetentionChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='trip_clean_c_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.evaluations = self.root / 'evaluations'
        self.evaluations.mkdir()
        state = {'entity': 'lamp', 'attribute': 'functional',
                 'after_i': 'broken', 'needed_by_j': 'functional'}
        examples = {'toy': {'confl_pairs': [(0, 1)],
                            'gold_states': {'0-1': {'contra': [state], 'nondefault': []}}}}
        items = [{'example_id': 'toy', 'swap': order, 'gold_letter': 'AB'[order],
                  'prompt': f'prompt {order}'} for order in (0, 1)]
        self.context = {'examples': examples,
                        'items': {(row['example_id'], row['swap']): row for row in items},
                        'prompts': {row['prompt']: row for row in items}}
        self.rows = [{'example_id': 'toy', 'swap': item['swap'],
                      'raw': json.dumps({'plausible': item['gold_letter'], 'conflict': [1, 2], 'state': state}),
                      **dict.fromkeys(analysis.METRICS, 1), 'n_tokens': 50, 'truncated': False}
                     for item in items]

    def write_endpoint(self, run='formal_sft_s1', split='dev'):
        path = self.evaluations / f'{run}_full_{split}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        model = f'checkpoints/{run}/hf_model' if run.startswith('formal_sft_s') else f'checkpoints/{run}/hf_step200'
        summary = {'status': 'complete', 'complete_pair_coverage': True,
                   'name': run, 'split': split, 'mode': 'full', 'thinking': False,
                   'model': model, 'n': 2, **dict.fromkeys(analysis.METRICS, 1),
                   'predictions_sha256': analysis.digest(path),
                   'evaluation_config': {'run': run, 'split': split, 'model': model,
                                         'thinking': False, 'max_tokens': 512, 'backend': 'vllm',
                                         'greedy': True, 'tp': 1}}
        path.with_suffix('.summary.json').write_text(json.dumps(summary))
        return path, summary

    def test_isolated_run_names_require_three_distinct_seeds(self):
        self.assertEqual(analysis.parse_runs(analysis.DEFAULT_RUNS)[3], 'ipc_check_sft_answer_s3')
        for names in (['formal_sft_answer_s1', *analysis.DEFAULT_RUNS[1:]],
                      [analysis.DEFAULT_RUNS[0]] * 3, analysis.DEFAULT_RUNS[:2]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                analysis.parse_runs(names)

    def test_pairing_rejects_different_identities_or_missing_order(self):
        row = dict.fromkeys(analysis.METRICS, 1)
        for before, after in (({('a', 0): row}, {('b', 0): row}),
                              ({('a', 0): row}, {('a', 0): row})):
            with self.assertRaises(ValueError):
                analysis.compare_predictions(before, after)

    def test_pair_order_stays_together_during_bootstrap(self):
        before = {('a', 0): dict.fromkeys(analysis.METRICS, 0),
                  ('a', 1): dict.fromkeys(analysis.METRICS, 1)}
        after = {('a', 1): dict.fromkeys(analysis.METRICS, 0),
                 ('a', 0): dict.fromkeys(analysis.METRICS, 1)}
        change, pairs, differences = analysis.compare_predictions(before, after)
        self.assertEqual(pairs, ['a'])
        self.assertEqual(change['verif_strict_lost'], 1)
        self.assertEqual(change['verif_strict_gained'], 1)
        self.assertEqual(change['verif_strict_retained_given_correct'], 0)
        intervals = analysis.bootstrap_changes([differences] * 3, samples=50)
        self.assertEqual(intervals['verif_strict'], {'low_pp': 0, 'high_pp': 0})

    def test_bootstrap_preserves_constant_paired_change(self):
        differences = {metric: [0.5, 0.5] for metric in analysis.METRICS}
        first = analysis.bootstrap_changes([differences] * 3, samples=70, seed=12)
        self.assertEqual(first, analysis.bootstrap_changes([differences] * 3, samples=70, seed=12))
        self.assertEqual(first['accuracy'], {'low_pp': 50, 'high_pp': 50})

    def test_endpoint_requires_frozen_metadata_hash_and_full_rescoring(self):
        path, summary = self.write_endpoint()
        evidence, scores, indexed = analysis.read_endpoint('formal_sft_s1', 'dev', self.evaluations, self.context)
        self.assertEqual(evidence['status'], 'complete')
        self.assertEqual(scores['verif_strict'], 1)
        self.assertEqual(len(indexed), 2)
        variants = [dict(summary, status='running'), dict(summary, predictions_sha256='wrong'),
                    dict(summary, evaluation_config={**summary['evaluation_config'], 'thinking': True}),
                    dict(summary, evaluation_config={**summary['evaluation_config'], 'max_tokens': 1024})]
        for changed in variants:
            with self.subTest(summary=changed):
                path.with_suffix('.summary.json').write_text(json.dumps(changed))
                evidence, scores, _ = analysis.read_endpoint('formal_sft_s1', 'dev', self.evaluations, self.context)
                self.assertEqual(evidence['status'], 'invalid_or_incomplete')
                self.assertIsNone(scores)

    def test_rescoring_rejects_missing_duplicate_and_false_scores(self):
        for rows in (self.rows[:1], [self.rows[0], self.rows[0]],
                     [{**self.rows[0], 'verif_strict': 0}, self.rows[1]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analysis.rescore(rows, self.context)

    def test_incomplete_three_seed_comparison_has_no_aggregate_or_table(self):
        self.write_endpoint()
        self.write_endpoint('ipc_check_sft_answer_s1')
        rows, summary = analysis.collect_split('dev', analysis.parse_runs(analysis.DEFAULT_RUNS),
                                               self.evaluations, self.context, 50, 1)
        self.assertEqual(summary['complete_seeds'], 1)
        self.assertNotIn('seed_statistics', summary)
        self.assertNotIn('verif_strict_after', rows[1])
        self.assertIsNone(analysis.latex_table({'dev': summary}))

    def test_default_and_no_predictions_do_not_open_test_annotations(self):
        for include_test in (False, True):
            out = self.root / str(include_test)
            args = ['--eval-dir', str(self.evaluations), '--out', str(out),
                    '--require-complete', '--skip-plots']
            if include_test:
                args.append('--include-test')
            with patch.object(analysis, 'context_for', return_value=self.context) as contexts, \
                    patch.object(analysis, 'collect_training_curves', return_value=([], [])), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analysis.main(args), 2)
            contexts.assert_called_once_with('dev')
            report = json.loads((out / 'analysis.json').read_text())
            self.assertFalse(report['test_used'])
            self.assertFalse((out / 'c_retention_results.tex').exists())


if __name__ == '__main__':
    unittest.main()
