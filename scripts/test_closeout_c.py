"""CPU checks for pairing, rescoring, incomplete runs, and checkpoint metadata."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_closeout_c as audit


class CloseoutCChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='trip_c_audit_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        root_patch = patch.object(audit, 'ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        state = {'entity': 'lamp', 'attribute': 'functional', 'after_i': 'broken', 'needed_by_j': 'functional'}
        self.examples = {'toy': {'confl_pairs': [(0, 1)], 'gold_states': {'0-1': {'contra': [state], 'nondefault': []}}}}
        self.items = [{'example_id': 'toy', 'swap': swap, 'gold_letter': 'AB'[swap], 'prompt': f'prompt {swap}'}
                      for swap in (0, 1)]
        self.rows = [{'example_id': 'toy', 'swap': item['swap'],
                      'raw': json.dumps({'plausible': item['gold_letter'], 'conflict': [1, 2], 'state': state}),
                      'accuracy': 1, 'consistency': 1, 'verif_strict': 1, 'truncated': False}
                     for item in self.items]

    def write_rows(self, rows):
        path = self.root / 'predictions.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return path

    def test_pairing_uses_identity_not_order(self):
        first = {('one', 0): dict.fromkeys(audit.METRICS, 1), ('two', 1): dict.fromkeys(audit.METRICS, 0)}
        last = {('two', 1): dict.fromkeys(audit.METRICS, 1), ('one', 0): dict.fromkeys(audit.METRICS, 1)}
        result = audit.paired_changes(first, last)
        self.assertEqual(result['verif_strict_delta_pp'], 50)
        self.assertEqual(result['verif_strict_lost'], 0)
        self.assertEqual(result['verif_strict_gained'], 1)

    def test_pairing_rejects_different_inputs(self):
        with self.assertRaises(ValueError):
            audit.paired_changes({('one', 0): {}}, {('two', 0): {}})

    def test_full_outputs_are_independently_rescored(self):
        stats, found = audit.verify_predictions(self.write_rows(list(reversed(self.rows))), self.examples, self.items)
        self.assertEqual(stats['n'], 2)
        self.assertEqual(stats['verif_strict'], 1)
        self.assertEqual(stats['rescoring_mismatches'], 0)
        self.assertEqual(len(found), 2)

    def test_duplicate_missing_and_forged_scores_are_rejected(self):
        variants = [self.rows[:1], [self.rows[0], self.rows[0]],
                    [{**self.rows[0], 'verif_strict': 0}, self.rows[1]]]
        for rows in variants:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit.verify_predictions(self.write_rows(rows), self.examples, self.items)

    def test_future_run_stays_pending_without_outputs(self):
        row, details, curves = audit.audit_rl('ipc_check_sft_answer_s1', self.examples, self.items, {'jobs': {}})
        self.assertEqual(row['status'], 'pending')
        self.assertNotIn('verif_strict_after', row)
        self.assertEqual(curves, [])
        self.assertEqual(len(details['missing_train_steps']), 200)

    def test_all_checkpoint_shards_are_required(self):
        directory = self.root / 'model'
        directory.mkdir()
        for name in ('tokenizer.json', 'tokenizer_config.json', 'processor_config.json'):
            (directory / name).write_text('{}')
        (directory / 'config.json').write_text(json.dumps({'architectures': ['Qwen3_5ForConditionalGeneration']}))
        (directory / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'part1.safetensors', 'b': 'part2.safetensors'}}))
        for name in ('part1.safetensors', 'part2.safetensors'):
            (directory / name).write_bytes(bytes(128))
        self.assertTrue(audit.checkpoint_files(directory)['valid_structure'])
        (directory / 'part2.safetensors').unlink()
        self.assertFalse(audit.checkpoint_files(directory)['valid_structure'])

    def test_recovery_excludes_abandoned_steps_after_checkpoint(self):
        folder = self.root / 'outputs/run'
        archived = self.root / 'outputs/recovery/run'
        folder.mkdir(parents=True)
        archived.mkdir(parents=True)
        def records(steps):
            return ''.join(json.dumps({'step': step, 'data': {'training/global_step': step}}) + '\n' for step in steps)
        (folder / 'metrics.jsonl').write_text(records(range(51, 201)))
        (archived / 'metrics.jsonl').write_text(records(range(1, 53)))
        job = {'history': [{'archive': 'outputs/recovery/run', 'reason': 'Resume from checkpoint 50'}]}
        result = audit.training_coverage(folder, job)
        self.assertEqual(result['committed_step_count_with_archives'], 200)
        self.assertEqual(result['missing_train_steps'], [])
        self.assertEqual(result['archived_training_segments'][0]['discarded_after_checkpoint'], 2)


if __name__ == '__main__':
    unittest.main()
