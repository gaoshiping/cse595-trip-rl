"""CPU checks for external data loading, offline settings and review preservation."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import trip_data
from build_challenge import load_dev, write_review_packet
from eval_challenge import offline_mode


class ChallengePortabilityTests(unittest.TestCase):
    def test_external_source_is_temporary_even_if_loading_fails(self):
        previous = trip_data.ORIG
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "www_2s_new.json"
            source.write_text("[]")

            def inspect_source(split):
                self.assertEqual(split, "dev")
                self.assertEqual(Path(trip_data.ORIG), source.resolve())
                raise ValueError("bad source fixture")

            with patch.object(trip_data, "load", side_effect=inspect_source):
                with self.assertRaisesRegex(ValueError, "bad source fixture"):
                    load_dev(source)
        self.assertEqual(trip_data.ORIG, previous)

    def test_existing_review_decisions_are_not_erased(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            worksheet = folder / "human_review.tsv"
            original = "example_id\treviewer\tdecision\nexample\tMember D\taccept\n"
            worksheet.write_text(original)
            write_review_packet([], folder)
            self.assertEqual(worksheet.read_text(), original)

    def test_first_download_is_allowed_unless_offline_is_requested(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(offline_mode())
        for value in ("1", "true", "YES", "on"):
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": value}):
                self.assertTrue(offline_mode())
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
            self.assertFalse(offline_mode())


if __name__ == "__main__":
    unittest.main()
