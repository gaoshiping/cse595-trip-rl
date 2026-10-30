"""CPU tests for interrupted-run recovery and immutable challenge input checks."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from eval_challenge import frozen_corpus_hash, prepare_attempt


class ChallengeRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "demo_challenge.jsonl"
        self.summary = self.root / "demo_challenge.summary.json"
        self.items = [{"example_id": "demo", "swap": i} for i in (0, 1)]
        self.config = {"model": "example/model", "corpus_sha256": "example-hash",
                       "max_tokens": 512, "backend": "vllm"}

    def write_complete(self):
        self.output.write_text("".join(json.dumps(x) + "\n" for x in self.items))
        summary = {"status": "complete", "evaluation_config": self.config,
                   "n_inputs": 2, "by_variant": {"original": {"n_inputs": 2}},
                   "paired_perturbations": {}, "context_contrasts": {},
                   "predictions_sha256": hashlib.sha256(self.output.read_bytes()).hexdigest()}
        self.summary.write_text(json.dumps(summary))
        return summary

    def test_matching_complete_result_is_cached_without_changes(self):
        summary = self.write_complete()
        original_bytes = self.output.read_bytes()
        got = prepare_attempt(self.output, self.summary, self.config, self.items)
        self.assertEqual(got, summary)
        self.assertEqual(self.output.read_bytes(), original_bytes)
        self.assertFalse((self.root / "_attempts").exists())

    def test_changed_model_or_cli_does_not_replace_completed_results(self):
        self.write_complete()
        for key, value in (("model", "different/model"), ("max_tokens", 768),
                           ("corpus_sha256", "different-corpus")):
            changed = dict(self.config, **{key: value})
            with self.assertRaisesRegex(ValueError, "different model/data/CLI"):
                prepare_attempt(self.output, self.summary, changed, self.items)
            self.assertTrue(self.summary.exists())
            self.assertFalse((self.root / "_attempts").exists())

    def test_partial_predictions_are_archived_before_restart(self):
        content = '{"example_id":"demo","swap":0}\n{"incomplete":'
        self.output.write_text(content)
        self.output.with_suffix(".tmp").write_text("unfinished temporary output")
        result = prepare_attempt(self.output, self.summary, self.config, self.items)
        self.assertIsNone(result)
        archives = list((self.root / "_attempts").glob("*/*"))
        self.assertEqual(len(archives), 1)
        self.assertEqual((archives[0] / self.output.name).read_text(), content)
        self.assertTrue((archives[0] / self.output.with_suffix(".tmp").name).exists())
        self.assertFalse(self.output.exists())
        run = json.loads(self.output.with_suffix(".run.json").read_text())
        self.assertEqual(run["status"], "running")
        self.assertEqual(run["evaluation_config"], self.config)

    def test_corrupt_summary_or_predictions_can_restart(self):
        self.write_complete()
        self.output.write_text('{"broken":')
        self.assertIsNone(prepare_attempt(self.output, self.summary, self.config, self.items))
        self.assertTrue(list((self.root / "_attempts").glob("*/*/*.jsonl")))
        self.summary.write_text('{"broken":')
        self.assertIsNone(prepare_attempt(self.output, self.summary, self.config, self.items))

    def test_explicit_rerun_preserves_completed_predictions(self):
        self.write_complete()
        previous = self.output.read_bytes()
        changed = dict(self.config, model="another/model")
        self.assertIsNone(prepare_attempt(self.output, self.summary, changed, self.items, overwrite=True))
        archived = next((self.root / "_attempts").glob("*/*/*.jsonl"))
        self.assertEqual(archived.read_bytes(), previous)

    def test_frozen_marker_and_manifest_are_both_required(self):
        data = self.root / "data.jsonl"
        data.write_text("{}\n")
        sha = hashlib.sha256(data.read_bytes()).hexdigest()
        manifest = self.root / "manifest.json"
        marker = self.root / "frozen.json"
        manifest.write_text(json.dumps({"sha256": sha}))
        marker.write_text(json.dumps({"frozen_sha256": sha}))
        self.assertEqual(frozen_corpus_hash(data, marker), sha)
        marker.write_text(json.dumps({"frozen_sha256": "changed"}))
        with self.assertRaises(ValueError):
            frozen_corpus_hash(data, marker)
        marker.write_text(json.dumps({"frozen_sha256": sha}))
        data.write_text('{"new":true}\n')
        with self.assertRaises(ValueError):
            frozen_corpus_hash(data, marker)


if __name__ == "__main__":
    unittest.main()
