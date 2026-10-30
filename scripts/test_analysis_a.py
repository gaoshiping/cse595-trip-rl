"""Protect human annotations when the automated analysis refreshes."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import analyze_degradation as analysis
import download_data
from analyze_degradation import PILOT_RUNS, audit_pair_info, audit_sample, select_runs


class AuditPreservationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='trip_audit_test_')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def annotated_pair(self):
        public = self.root / 'human_audit_blinded.tsv'
        private = self.root / 'human_audit_private_key.json'
        public.write_text('audit_id\tanswer_correct\treview_notes\nAUDIT-001\tyes\tKeep this human note\n')
        private.write_text(json.dumps([{'audit_id': 'AUDIT-001', 'run': 'original_pilot'}]))
        return {p: p.read_bytes() for p in (public, private)}

    def test_existing_annotations_and_mapping_are_preserved(self):
        original = self.annotated_pair()
        # No sampling inputs are supplied: refreshing must reuse the pair.
        result = audit_sample(self.root, [], {}, random.Random(595))
        self.assertEqual(result['action'], 'preserved')
        self.assertEqual(result['samples'], 1)
        self.assertEqual({p: p.read_bytes() for p in original}, original)

    def test_missing_counterpart_does_not_overwrite_sheet(self):
        public = self.root / 'human_audit_blinded.tsv'
        public.write_text('audit_id\treview_notes\nAUDIT-001\tDo not erase\n')
        original = public.read_bytes()
        with self.assertRaisesRegex(ValueError, 'Incomplete human audit pair'):
            audit_sample(self.root, [], {}, random.Random(595))
        self.assertEqual(public.read_bytes(), original)
        self.assertFalse((self.root / 'human_audit_private_key.json').exists())

    def test_mismatched_pair_is_preserved_and_reported(self):
        self.annotated_pair()
        key = self.root / 'human_audit_private_key.json'
        key.write_text(json.dumps([{'audit_id': 'AUDIT-999'}]))
        original = {p: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, 'identities differ'):
            audit_sample(self.root, [], {}, random.Random(595))
        self.assertEqual({p: p.read_bytes() for p in original}, original)

    def test_explicit_regeneration_publishes_new_complete_pair(self):
        original = self.annotated_pair()
        examples = {str(i): {'stories': [[f'First story {i}.'], [f'Second story {i}.']]}
                    for i in range(3)}
        records = [dict(run=run, step=step, example_id=str(i), swap=0,
                        output=f'Response {run} {step} {i}', diag={'error_stage': 'fully_correct'})
                   for run in PILOT_RUNS for step in (0, 100, 200) for i in range(3)]
        result = audit_sample(self.root, records, examples, random.Random(595), regenerate=True)
        destination = Path(result['directory'])
        self.assertEqual(result['action'], 'regenerated_new_version')
        self.assertEqual(destination.parent, self.root / 'audit_versions')
        self.assertEqual(audit_pair_info(destination)['samples'], 120)
        self.assertEqual({p: p.read_bytes() for p in original}, original)
        with (destination / 'human_audit_blinded.tsv').open(newline='') as handle:
            rows = list(csv.DictReader(handle, delimiter='\t'))
        self.assertTrue(all(row['answer_correct'] == '' and row['review_notes'] == '' for row in rows))
        self.assertEqual(len(list(destination.parent.iterdir())), 1)


    def test_one_available_checkpoint_produces_small_audit(self):
        examples = {'sample': {'stories': [['First story.'], ['Second story.']]}}
        records = [dict(run='my_run', step=50, example_id='sample', swap=0,
                        output='A saved response', diag={'error_stage':'wrong_state'})]
        result = audit_sample(self.root, records, examples, random.Random(595))
        self.assertEqual(result['samples'], 1)


class RunSelectionTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='trip_runs_test_')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_explicit_run_does_not_require_historical_outputs(self):
        (self.root/'outputs/my_run/val').mkdir(parents=True)
        self.assertEqual(select_runs(self.root, ['my_*']), (['my_run'], []))

    def test_default_uses_available_pilot_and_reports_missing(self):
        (self.root/'outputs'/PILOT_RUNS[0]/'val').mkdir(parents=True)
        runs, missing = select_runs(self.root)
        self.assertEqual(runs, PILOT_RUNS[:1])
        self.assertEqual(missing, PILOT_RUNS[1:])

    def test_empty_checkout_explains_missing_research_outputs(self):
        with self.assertRaisesRegex(ValueError, 'not included in Git'):
            select_runs(self.root)

    def test_missing_optional_baseline_configs_do_not_block_analysis(self):
        with mock.patch.object(analysis, 'ROOT', self.root):
            result = analysis.config_audit(self.root)
        self.assertEqual(result['status'], 'not_available')


class DataDownloadTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='trip_download_test_')
        self.addCleanup(self.directory.cleanup)
        self.destination = Path(self.directory.name)/'www_2s_new.json'
        self.payload = b'{"test_fixture": true}\n'
        patcher = mock.patch.object(download_data, 'EXPECTED_SHA256', hashlib.sha256(self.payload).hexdigest())
        patcher.start(); self.addCleanup(patcher.stop)

    def test_verified_existing_file_is_reused_without_network(self):
        self.destination.write_bytes(self.payload)
        with mock.patch.object(download_data.urllib.request, 'urlopen') as network:
            self.assertEqual(download_data.download(self.destination), 'reused')
            network.assert_not_called()

    def test_different_existing_file_is_preserved(self):
        self.destination.write_bytes(b'original user file')
        with mock.patch.object(download_data.urllib.request, 'urlopen') as network:
            with self.assertRaises(FileExistsError):
                download_data.download(self.destination)
            network.assert_not_called()
        self.assertEqual(self.destination.read_bytes(), b'original user file')

    def test_matching_download_is_published_and_temp_removed(self):
        with mock.patch.object(download_data.urllib.request, 'urlopen', return_value=io.BytesIO(self.payload)):
            self.assertEqual(download_data.download(self.destination), 'downloaded')
        self.assertEqual(self.destination.read_bytes(), self.payload)
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])

    def test_corrupt_download_is_not_installed(self):
        with mock.patch.object(download_data.urllib.request, 'urlopen', return_value=io.BytesIO(b'wrong bytes')):
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                download_data.download(self.destination)
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_file_created_during_download_is_not_replaced(self):
        def response(*args, **kwargs):
            self.destination.write_bytes(b'created by another process')
            return io.BytesIO(self.payload)
        with mock.patch.object(download_data.urllib.request, 'urlopen', side_effect=response):
            with self.assertRaises(FileExistsError):
                download_data.download(self.destination)
        self.assertEqual(self.destination.read_bytes(), b'created by another process')
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])


if __name__ == '__main__':
    unittest.main()
