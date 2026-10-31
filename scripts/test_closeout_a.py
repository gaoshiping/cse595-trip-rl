"""CPU checks for closeout selection, source protection, and scorer caveats."""
import json
from pathlib import Path
import tempfile
import unittest

from analyze_closeout_a import discover_runs, selected_pair_source
from finalize_assistant_review import validate_decisions
from trip_common import state_match


class CloseoutTests(unittest.TestCase):
    def test_story_can_mix_explicit_and_fallback_pairs(self):
        ex = {'gold_states': {'0-1': {'contra': [{'entity': 'cup'}]},
                              '0-2': {'contra': []}}}
        self.assertEqual(selected_pair_source('ipc_check_answer_s1',
            json.dumps({'conflict': [1, 2]}), ex), 'explicit')
        self.assertEqual(selected_pair_source('ipc_check_answer_s1',
            json.dumps({'conflict': [1, 3]}), ex), 'fallback')
        self.assertEqual(selected_pair_source('grpo_rf_answer_s1',
            json.dumps({'conflict': {'story': 'A', 'i': 1, 'j': 3}}), ex), 'fallback')
        self.assertEqual(selected_pair_source('ipc_check_answer_s1',
            json.dumps({'conflict': [0, 3]}), ex), 'non_gold_pair')

    def test_runs_explicit_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for run in ('mine_1', 'mine_2'):
                (root / 'outputs' / run / 'val').mkdir(parents=True)
            self.assertEqual(discover_runs(root, ['mine_*', 'mine_1']), ['mine_1', 'mine_2'])
            with self.assertRaisesRegex(ValueError, 'No saved validation outputs'):
                discover_runs(root, ['unavailable'])

    def test_every_review_id_needs_an_individual_decision(self):
        row = dict(audit_id='AUDIT-001', answer_matches_dataset='yes', conflict_semantic='no',
                   state_explains_conflict='no', format_complete='yes', error_tags='wrong_entity',
                   reason_zh='具体故事中盒子被丢弃，模型却解释人物穿衣，未解释盒子可获得性。')
        self.assertEqual(list(validate_decisions([row], ['AUDIT-001'])), ['AUDIT-001'])
        with self.assertRaisesRegex(ValueError, 'cover exactly'):
            validate_decisions([row], ['AUDIT-001', 'AUDIT-002'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_decisions([row, row], ['AUDIT-001'])
        with self.assertRaisesRegex(ValueError, 'concrete row-specific'):
            validate_decisions([dict(row, reason_zh='')], ['AUDIT-001'])

    def test_frozen_scorer_limits_are_documented_not_changed(self):
        # These characterize the existing metric, not desired semantic behavior.
        gold = {'entity': 'shorts', 'attribute': 'location', 'after_i': None,
                'needed_by_j': 'is put on'}
        pred = {'entity': 'shorts', 'attribute': 'location', 'after_i': 'open',
                'needed_by_j': 'edible'}
        self.assertTrue(state_match(pred, [gold], strict=True))
        unknown = {'entity': 'John', 'attribute': 'hygiene', 'after_i': None, 'needed_by_j': None}
        self.assertTrue(state_match(dict(unknown, after_i='arbitrary', needed_by_j='arbitrary'),
                                    [unknown], strict=True))
        meaningful = {'entity': 'oven', 'attribute': 'running', 'after_i': 'turned off',
                      'needed_by_j': 'turned on'}
        gold_power = {'entity': 'oven', 'attribute': 'power', 'after_i': 'unpowered',
                      'needed_by_j': 'powered'}
        self.assertFalse(state_match(meaningful, [gold_power], strict=True))


if __name__ == '__main__':
    unittest.main()
