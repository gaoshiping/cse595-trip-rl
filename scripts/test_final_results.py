"""CPU-only checks of final coverage, identity joins, and uncertainty units."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analyze_final_results import (choose_source, cluster_ci, pair_matrix, registry,
                                   summarize_methods, verify_rows)
from trip_common import build_items, score


def fixture():
    ex = {'example_id': 'toy', 'label': 0,
          'stories': [['The oven was switched on.', 'It baked a cake.'],
                      ['The oven lost power.', 'It baked a cake.']],
          'confl_pairs': [(0, 1)],
          'gold_states': {'0-1': {'contra': [{'entity': 'oven', 'attribute': 'power',
                           'after_i': 'unpowered', 'needed_by_j': 'powered'}], 'nondefault': []}}}
    items = build_items([ex]); rows = []
    for item in items:
        pred = {'plausible': item['gold_letter'], 'conflict': [1, 2],
                'state': {'entity': 'oven', 'attribute': 'power', 'after_i': 'unpowered', 'needed_by_j': 'powered'}}
        rows.append({**score(item, ex, pred), 'example_id': 'toy', 'swap': item['swap'],
                     'gold_letter': item['gold_letter'], 'pred': pred, 'raw': json.dumps(pred)})
    return {'toy': ex}, items, rows


class FinalResultsTests(unittest.TestCase):
    def test_registry_contains_base_and_fifteen_clean_models(self):
        entries = registry()
        self.assertEqual(len(entries), 16)
        self.assertEqual(len({e['run'] for e in entries}), 16)
        self.assertEqual(entries[0], {'run': 'base', 'method': 'base', 'seed': 0})
        self.assertTrue(all(e['run'].startswith(('ipc_check_', 'formal_sft_')) for e in entries[1:]))

    def test_identity_join_and_stored_score_validation(self):
        examples, items, rows = fixture()
        entry = {'run': 'ipc_check_answer_s1', 'method': 'answer', 'seed': 1}
        ds = verify_rows(list(reversed(rows)), entry, 'dev', examples, items)
        self.assertEqual(sum(d['verif_strict'] for d in ds), 2)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            verify_rows([rows[0], rows[0]], entry, 'dev', examples, items)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            verify_rows(rows[:1], entry, 'dev', examples, items)
        with self.assertRaises(AssertionError):
            verify_rows([dict(rows[0], accuracy=0), rows[1]], entry, 'dev', examples, items)
        with self.assertRaisesRegex(ValueError, 'gold label'):
            verify_rows([dict(rows[0], gold_letter='B'), rows[1]], entry, 'dev', examples, items)

    def test_bootstrap_keeps_both_orders_together(self):
        rows = [dict(example_id=e, swap=s, accuracy=s, consistency=s, verif_strict=s)
                for e in ('one', 'two', 'three') for s in (0, 1)]
        _, matrix = pair_matrix(rows)
        ci = cluster_ci(matrix, np.random.default_rng(1), 1000)
        self.assertTrue(all(v == .5 for v in ci.values()))
        with self.assertRaisesRegex(ValueError, 'both A/B orders'):
            pair_matrix(rows[:-1])

    def test_test_never_falls_back_to_development(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); ev = root / 'results/final/evaluations'
            entry = {'run': 'ipc_check_answer_s1', 'method': 'answer', 'seed': 1}
            prior = root / 'outputs/ipc_check_answer_s1/val/200.jsonl'
            prior.parent.mkdir(parents=True); prior.write_text('{}\n')
            prior.parents[1].joinpath('formal_completed.json').write_text('{}')
            self.assertIsNotNone(choose_source(root, ev, entry, 'dev')[0])
            self.assertIsNone(choose_source(root, ev, entry, 'test')[0])
            ev.mkdir(parents=True)
            final = ev / 'ipc_check_answer_s1_full_dev.jsonl'; final.write_text('{}\n')
            self.assertIsNone(choose_source(root, ev, entry, 'dev')[0])
            final.with_suffix('.summary.json').write_text('{}')
            self.assertEqual(choose_source(root, ev, entry, 'dev')[0], final)

    def test_seed_sd_is_sample_sd_and_base_has_none(self):
        keys = ('accuracy', 'consistency', 'verif_strict', 'format_ok',
                'verified_selected_explicit_rate', 'verified_selected_fallback_rate',
                'both_orders_correct_accuracy', 'both_orders_correct_verif')
        records = []
        for seed, value in [(1, 0), (2, .5), (3, 1)]:
            records.append(dict(split='dev', method='answer', subset='all', seed=seed,
                                n_inputs=644, n_story_pairs=322, **dict.fromkeys(keys, value)))
        records.append(dict(split='dev', method='base', subset='all', seed=0,
                            n_inputs=644, n_story_pairs=322, **dict.fromkeys(keys, .25)))
        result = {r['method']: r for r in summarize_methods(records)}
        self.assertEqual(result['answer']['accuracy_mean'], .5)
        self.assertEqual(result['answer']['accuracy_sd'], .5)
        self.assertTrue(result['answer']['complete_three_seeds'])
        self.assertIsNone(result['base']['accuracy_sd'])
        self.assertEqual(result['base']['expected_runs'], 1)


if __name__ == '__main__':
    unittest.main()
