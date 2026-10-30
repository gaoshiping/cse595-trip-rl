"""Check the reward intervention against real TRIP training annotations."""
import copy
import json
import unittest

from trip_data import load
from verl_reward_trip import compute_score


class RewardInterventionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for ex in load('train'):
            for pair in ex['confl_pairs']:
                states = ex['gold_states'][f'{pair[0]}-{pair[1]}']['contra']
                if states:
                    cls.gold = {'gold_letter': 'A', 'confl_pairs': ex['confl_pairs'], 'gold_states': ex['gold_states']}
                    cls.correct = {'plausible': 'A', 'conflict': [n + 1 for n in pair], 'state': states[0]}
                    return
        raise AssertionError('No annotated contradiction found')

    def reward(self, obj, mode):
        return compute_score(solution_str=json.dumps(obj), extra_info={'gold': json.dumps(self.gold)}, mode=mode)

    def test_correct_response_gets_expected_tier_rewards(self):
        for mode, expected in [('answer', 1.1), ('answer_conflict', 1.6), ('tiered', 2.1)]:
            result = self.reward(self.correct, mode)
            self.assertAlmostEqual(result['score'], expected)
            self.assertEqual(result['verif_strict'], 1)

    def test_wrong_state_only_loses_state_reward(self):
        obj = copy.deepcopy(self.correct)
        obj['state']['entity'] = 'nonexistent_entity_xyz'
        self.assertAlmostEqual(self.reward(obj, 'answer_conflict')['score'], 1.6)
        self.assertAlmostEqual(self.reward(obj, 'tiered')['score'], 1.6)
        self.assertEqual(self.reward(obj, 'tiered')['verif_strict'], 0)

    def test_invalid_sentences_do_not_earn_conflict_reward(self):
        obj = copy.deepcopy(self.correct)
        obj['conflict'] = [0, 1]
        self.assertAlmostEqual(self.reward(obj, 'answer_conflict')['score'], 1.1)

    def test_wrong_choice_gates_both_explanation_rewards(self):
        obj = copy.deepcopy(self.correct)
        obj['plausible'] = 'B'
        for mode in ('answer_conflict', 'tiered'):
            self.assertAlmostEqual(self.reward(obj, mode)['score'], 0.1)

    def test_missing_fields_do_not_get_format_bonus(self):
        self.assertAlmostEqual(self.reward({'plausible': 'A'}, 'answer_conflict')['score'], 1.0)


if __name__ == '__main__':
    unittest.main()
