"""Recovery tests on disposable directories; never modifies real experiment runs."""
import json
from pathlib import Path
import tempfile
import unittest

from prepare_sft_retry import choose_action, parser


class RetryChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.args = parser().parse_args(['--exp', 'example', '--seed', '2'])
        self.out = self.root / 'outputs/example'
        self.hf = self.root / 'checkpoints/example/hf_model'

    def tearDown(self):
        self.temp.cleanup()

    def create_training(self, complete=False):
        self.out.mkdir(parents=True)
        args = vars(self.args).copy()
        args['data_dir'] = str(args['data_dir'])
        (self.out / 'run_manifest.json').write_text(json.dumps({'args': args, 'optimizer_steps_planned': 162}))
        self.hf.mkdir(parents=True)
        (self.hf / 'config.json').write_text(json.dumps({'architectures': ['Qwen3_5ForConditionalGeneration']}))
        for name in ('tokenizer.json', 'tokenizer_config.json', 'processor_config.json'):
            (self.hf / name).write_text('{}')
        (self.hf / 'model.safetensors').write_bytes(b'X' * 128)
        if complete:
            (self.out / 'completed.json').write_text(json.dumps({'experiment': 'example', 'steps': 162, 'hf_model': str(self.hf)}))

    def test_new_run(self):
        self.assertEqual(choose_action(self.args, self.root), 'train')

    def test_complete_training_reuses_weights(self):
        self.create_training(True)
        self.assertEqual(choose_action(self.args, self.root), 'evaluate')
        self.assertTrue(self.hf.exists())
        self.assertTrue((self.out / 'completed.json').exists())

    def test_incomplete_training_archived(self):
        self.create_training(False)
        self.assertEqual(choose_action(self.args, self.root), 'train')
        self.assertFalse(self.out.exists())
        self.assertFalse(self.hf.exists())
        self.assertEqual(len(list((self.root / 'outputs/failures').glob('*/run_manifest.json'))), 1)
        self.assertEqual(len(list((self.root / 'checkpoints/failures').glob('*/hf_model/model.safetensors'))), 1)

    def test_mismatched_seed_is_not_overwritten(self):
        self.create_training(True)
        self.args.seed = 3
        with self.assertRaises(ValueError):
            choose_action(self.args, self.root)
        self.assertTrue(self.hf.exists())

    def test_missing_shard_forces_preserved_restart(self):
        self.create_training(True)
        (self.hf / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight': 'missing.safetensors'}}))
        self.assertEqual(choose_action(self.args, self.root), 'train')
        self.assertEqual(len(list((self.root / 'outputs/failures').glob('*/completed.json'))), 1)

    def test_valid_generation_finishes_without_retraining(self):
        self.create_training(True)
        folder = self.root / 'results/formal/sft'
        folder.mkdir(parents=True)
        rows = [{'example_id': str(i // 2), 'swap': i % 2, 'accuracy': 1, 'consistency': 1, 'verif_strict': 1} for i in range(644)]
        summary = {'n': 644, 'split': 'dev', 'mode': 'full', 'thinking': False,
                   'model': str(self.hf), 'accuracy': 1, 'consistency': 1, 'verif_strict': 1}
        (folder / 'example_full_dev.summary.json').write_text(json.dumps(summary))
        (folder / 'example_full_dev.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        marker = {**summary, 'status': 'sft_and_development_evaluation_complete', 'max_new_tokens': 512,
                  'hf_model': str(self.hf)}
        (self.out / 'evaluated.json').write_text(json.dumps(marker))
        self.assertEqual(choose_action(self.args, self.root), 'done')


if __name__ == '__main__':
    unittest.main()
